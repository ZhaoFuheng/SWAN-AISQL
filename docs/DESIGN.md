# SWAN AI-SQL — design

The organising question: **a semantic predicate costs an LLM call; everything else is cheap.**
So the optimizer's job is to make each AI predicate see the fewest possible *distinct* inputs,
and never to change the answer while doing it.

That yields one cost rule and one correctness rule, and every stage below is an instance of them:

* **Cost.** Minimise `distinct(prompts)` evaluated, not rows scanned. Relational work is free by
  comparison; spending it to avoid a call is always right.
* **Correctness.** Every stage is result-preserving *on its own*. Each has a parity test that runs
  the same query with the stage disabled and asserts an identical result set. A stage that
  cannot preserve results is not merged, however large the win. An error is a result too: a
  query that fails without a stage fails with the same error with it.

---

## 1. Vocabulary

* **AI call** — `ai_filter`, `ai_classify`, `ai_score` or `ai_complete`: one LLM request per
  distinct input.
* **Leaf** — a boolean predicate built around exactly one AI call: `ai_filter(p)`,
  `ai_classify(x) = 'a'`, `ai_score(x) * 10 > 5`, `lower(ai_complete(x)) IN ('yes', 'true')`, a
  `CASE` over the same call twice. The call is asked once and the surrounding expression is
  applied to its answer. Besides the call, a leaf may only read constants.
* **Node** — a WHERE clause's AND/OR/NOT tree over its leaves, folded into one operator argument.
  A node carries the tree and its leaves; it does **not** fix the order they are evaluated in.
* **Region** — the operator that switches currency (§2): rows in, one dictionary of distinct
  inputs per leaf, verdicts out, fanned back to the rows.
* **Factor graph** — the region's form for a semantic join: one dictionary per join side, and the
  node's leaves split into per-side checks and per-pair checks. An inner equi-join between two
  sides is absorbed as an *exact* edge: its key confines the pair domain to equal-key buckets.

---

## 2. Two currencies

Relational operators move **rows**. AI evaluation consumes **distinct values**.

The region folds its input into a dictionary of distinct inputs plus multiplicities, fires the LLM
once per dictionary entry, and fans the results back out by count. Switching to distinct-value
currency as early and as widely as possible is the single biggest lever in the system: a join
fan-out that repeats a row 50 times would otherwise repeat its prompt 50 times.

Three consequences follow.

* **Calls are dispatched per distinct input, not per row or per batch.** The region hands each new
  distinct input to a request pool the moment it is known, and applies each answer the moment it
  lands (asynchronous iteration), so no call waits for a batch to fill or to finish. It never
  speculates on a call the query would not have made. Under a pushed LIMIT it counts the rows that
  pass and stops at the k-th (§4).
* **Dictionaries are kept per leaf.** A node with several leaves keeps one dictionary per leaf on
  that leaf's own columns. Where the leaves read different join sides the dictionary is the *sum*
  of the sides, not their *product*. A later leaf is asked exactly for the inputs that still need
  it, in the order decided per row at run time (§4).
* **A semantic join never materialises its cross product.** The factor graph keeps one dictionary
  per side and enumerates only surviving pairs, so intermediate size is bounded by the pair domain
  that is still live, not by `|A| × |B|`. The join predicate is a conjunction of *factors*, each a
  Boolean tree (AND, OR, NOT) over leaves that read one side or the same two sides; a factor is
  evaluated per member or per pair as one unit that folds its tree three-valued and stops as soon
  as no open leaf could still make it true, so `a OR b` asks `b` only where `a` was false; which
  leaf a unit asks first is the minimum-expected-cost choice over the tree at the pass rates the
  factor's earlier units observed (`ai_leaf_prior`), so the disjunct most likely to decide an OR is
  asked first once the first units have answered. Any
  other shape, an OR or NOT that spans three sides, is taken as the *terms* of its disjunctive
  normal form: each term is a conjunctive graph over the same member dictionaries, run in turn,
  cheapest first, and a later term skips the members and pairs an earlier term already proved for
  every tuple through them; the results are united. The representation is the same for every
  shape, only the pruning is per term. The scheduler's own state follows the calls made, not the domain:
  per member it keeps counters and the partners it was asked with, and the pairs still to ask are enumerated
  from a cursor, never stored, so a join of two 100k-row sides is scheduled from a few megabytes. Only a
  cyclic edge graph, which takes the staged schedule and lists each edge's live pairs, is capped
  (`ai_factor_pair_limit`) and left to the region over the cross product beyond it.
* **A relational equi-join inside the semantic join never materialises its fan-out either.** When the
  node above an inner equi-join reads both sides (a side predicate on each, with or without a pair
  predicate), the graph takes the join's inputs as its sides and the join's equalities as an *exact*
  edge next to the semantic ones: a pair is admissible only when the key columns are equal and
  non-NULL, and no call decides it. A member's partner domain on that edge is its equal-key bucket
  on the other side, so pair leaves are asked within buckets only, and an exact edge with no pair
  leaf asks nothing at all: it exists to let unary deaths cross the join (a bucket whose members all
  failed on one side kills the other side's members unasked, the semantic counterpart of the
  relational semi-join reduction below it). Over keyed edges the order of the side predicates is the
  order of the conjuncts of a per-row filter: each side predicate is its own unit with its own observed
  pass rate, a member is asked one conjunct at a time, and the scheduler asks first the conjunct, of
  whichever side, whose failures free the most calls; a conjunct nobody has sampled yet goes first,
  so every conjunct is sampled before the conjuncts are compared, on an even share of one
  slot-round of calls per conjunct (the cold slice a per-row filter pays too). The emitted rows are
  the join of the survivors, nothing wider is ever built. The alternative placement, the two side predicates pushed below the join as separate regions,
  spends the same unary calls but can never skip a member on account of the other side's verdicts;
  the lifted node over the join's output spends the same calls but streams every joined pair through
  the region (a 1,000 × 1,000 join on one key: 43 s against 0.2 s for the graph, same answers).
* **A plain predicate between two tables narrows a pair domain without a key.** In
  `ai_filter(a.x, c.y) AND a.k + c.h > 2`, in a join `ON p1.id <> p2.id` or `ON a.g = c.h AND a.k > c.h`,
  a predicate that calls nothing decides which pairs may reach the model at all. Where an aggregate, a
  DISTINCT or an `EXISTS` reads the join, the graph takes such a predicate as a *pair filter* of the
  semantic edge between its two sides: it evaluates it once, before any call, into a bit matrix over
  the pairs of members, and a member's partners on that edge are the ones the predicate holds
  for (NULL is not true). It evaluates it as a join does: for the rows the keys of the graph's other
  joins leave (under `l JOIN m ON l.k = m.k` a row of `l` with no row in `m` meets no condition
  between `l` and `r`), the comparisons of one side with the other first, an equi-join's keys among
  them, and the rest for the pairs those keep, so a condition that cannot be computed for a row or a
  pair the keys remove (`l.v + r.v > 0` overflows there) never meets it. Where it cannot be computed
  for a pair that is left, the graph does not stop there: the pair stays, as one the condition may hold
  for, and the plain conditions as a whole decide. The query fails, before any call, exactly when
  they join the pair's two rows: each row has a partner under every join condition and no input of
  the join is empty, which is where the join of the plan without the graph computes the condition. A
  pair one of whose rows another join's condition removes, or that meets an empty input, raises
  nothing. What the model would answer about a row, and what the consumer above the join needs (a
  DISTINCT or an `EXISTS` stops at a row's first match), do not enter into it.
  The pairs asked are the pairs the filter keeps and nothing else, as in the
  plan the query writes; what the graph adds is what it adds to any semantic join: a side that only
  has to exist stops at its first match, and a count reads multiplicities in place of rows. An
  equality on the same two sides becomes part of the filter, and a predicate that turns out to read
  one side only (DuckDB rewrites `a.k + c.h > 2` to `a.k + a.g > 2` once it knows `a.g = c.h`) goes
  below the graph as that side's own filter. The graph declines, and the region over the join stays,
  where the predicate can fail on a value or draws, where it joins two tables the model is not asked
  about as a pair, where the pair domain is past `ai_factor_pair_limit` (the matrix is two bits per
  pair), and where the rows are the query's own result: there the region asks the same pairs and
  hands rows on as they are decided, while the graph answers only once every pair is. The limit is
  judged on estimated sizes. Where far more rows come than were estimated (an UNNEST is estimated at
  one row), past sixteen times the limit the graph keeps no matrix: it decides a member's partners
  again whenever it needs them and caches a bounded number of rows, which costs the predicate more
  than once per pair and changes neither the pairs asked nor the rows returned
  (`test/sql/factor_join/pair_filter.test`, `pair_filter_unmatched_pairs.test`,
  `pair_filter_join_removed_rows.test`, `pair_filter_error_when_reached.test`,
  `pair_filter_past_matrix_size.test`).

---

## 3. Plan-time pipeline

These are plan rewrites, in the order they run. They decide *how many* distinct inputs exist and
*what* each predicate is evaluated on. None of them decides the evaluation order — that is a
run-time decision (§4). The stages are ordered so that **all relational pruning happens before any
semantic decision**, and semantic placement happens before physical factorisation.

```
  pre-optimize hook   inline AI-bearing CTEs                                        (boundary removal)
  --- DuckDB built-ins run here: filter pushdown, join order, column pruning ---
  0  top-N first       ORDER BY plain keys LIMIT k: keep the k rows, then run the AI select list on them
  1  semi-join reduce  prune each base table by its join neighbours' keys, below the leaf's
                       AI stage (an ai_filter or an AI projection), so the LLM sees reduced rows
  2  pull-up           lift each AI predicate through every operator it commutes with, settle it
                       above the highest row-removing one, leave a speculative pre-filter at the leaf
                                                                               (semantic placement)
     cleanup           re-run column pruning / build-side choice after 1-2 reshaped the plan
  3  fold              group a filter's AI predicates into one node (tree + leaves)
  4  region            place the node, or a lone AI call, in a region: row -> distinct-value currency
  5  join factorize    a node over a chain of cross products and inner equi-joins becomes a factor graph
                       (pair domains, never the product; a join's equality is an exact edge; under an
                       aggregate, DISTINCT or EXISTS a plain predicate between two tables is a pair filter);
                       a region that reads one input of a cross product goes below it, behind a gate that
                       a one-row probe of the other input opens: an input without a row costs no call
                       (no probe, and no push, where the other input draws its rows or is not known
                       to return them to a second reader)
  6  limit / exists    push a LIMIT k or an EXISTS into the region or graph: stop once k survivors are known
                       (through a plain DISTINCT too: then k *distinct* survivors over the DISTINCT's columns;
                       a DISTINCT, min or max that reads one side of a join is an EXISTS on that side;
                       under ORDER BY plain keys LIMIT k the region's input is sorted by the keys first, and
                       the region stops at the k-th row that passes in that order)
```

**Why this order.** 1 and 2 decide *how many distinct inputs exist*; 3 decides *which predicates
travel together*; 4 and 5 decide *what they are evaluated on*; 6 decides *when to stop*. Each stage
matches the shape the previous one produced: the region wants one node in a filter of its own, the
factor graph wants a node over a cross product, the limit push-down wants a region or graph whose
result feeds nothing but the LIMIT. Reversing any adjacent pair loses that shape.

**Top-N first (stage 0).** For `SELECT ai_x(...) ... ORDER BY <plain column> LIMIT k`, DuckDB computes the
SELECT list, AI calls included, for every row and then keeps k. Stage 0 keeps the k rows first and calls the
LLM for those only (one SWAN 2.0 question: 745 calls -> 5). The answer is unchanged because the SELECT list
is computed row by row. It is skipped when the sort reads an AI result.

**Ordered LIMIT (stage 6).** For `SELECT ... WHERE ai_filter(...) ORDER BY <plain column> LIMIT k`, DuckDB asks the
predicate about every row and a top-N keeps k of the rows that pass. The keys read no model answer, so stage 6 sorts
the region's input by them and gives the region `LIMIT k + offset` in input order (EXPLAIN: `Limit Served: by row, in
sort order` over an `Order By`). The region then asks about the rows in key order and stops at the last one the top-N
needs: 400 rows at a 50 % pass rate under `LIMIT 5` take 10 calls on one slot and 20 on twenty, where the plan as
written makes 400. The top-N stays in the plan: it skips the OFFSET and returns the rows in the order asked for. The
answer is the plan as written's, because a region that serves a LIMIT by row hands on the first k passers of its input
(§4, *Which rows*); and the sort lists the input's other columns after the keys, so that rows which tie on the keys
are asked about in the same order on every run. A filter's plain conjuncts go below the sort, and a single predicate
that is more than a call (`NOT ai_filter(x)`, `ai_classify(x, ...) = 'red'`) is evaluated whole by the region, as
under a plain LIMIT. Left as planned: a key that reads a model answer (`ORDER BY ai_score(...)`: every row has to be
scored) or draws a value; a top-N over anything but the filter of a region's result (a DISTINCT, an aggregate, a
window or a factor graph in between, a predicate DuckDB evaluates itself); several predicates in a region above a join
(by row, where the LIMIT cannot be met, they made more calls than the plan as written); `ai_leaf_lookahead = 0`, which
keeps the waves, and `ai_limit = false`. `test/sql/limit/ordered_limit.test` compares every shape with the first k
rows of the full answer and pins the calls on one slot.

Sorting first moves two things: the keys are computed for the rows the predicate rejects too, and what stands above
the filter sees k rows where it saw every row that passes. So the plan is also left as it was where either can be
told from outside. A key that can raise an error (`ORDER BY CAST(txt AS INTEGER)`), or a plain condition beside the
predicate that can, would fail the query on a row it never had to read; `TRY_CAST` keeps both served. A SELECT-list
expression that draws a value (`nextval`, `random()`) would draw fewer, and hand other ones to the rows returned.
What remains is what a plain LIMIT does as well: an expression is spared the rows the early stop never reaches, so a
SELECT-list cast that would fail on a passing row far down the order is not computed for it.

**Every spelling of a predicate is the same leaf.** Because a leaf is *any* boolean expression around
one AI call, a predicate written as `lower(ai_complete(x)) IN ('yes', 'true')` is lifted, folded,
factorised and pushed exactly like a bare `ai_filter(p)`; the wrapper travels with the leaf and is
applied to the answer.

**The folded node gets a filter of its own.** When a WHERE clause mixes AI predicates with
relational ones, the node is installed in its own filter *above* the relational remainder. DuckDB
evaluates a conjunction through an adaptive filter that permutes conjunct order, so leaving the two
side by side could run the LLM node first over every row; a separate filter makes the cheap-first
order structural. A lone AI call above a join gets the same at the region stage: in
`WHERE ai_filter(a.x, c.y) AND abs(a.d - c.d) <= 3` the plain predicate cannot be a join condition, so
it shares the filter above the cross product, and a region built under that filter would fold every
pair. The plain conjuncts move into a filter of their own below the region, and the model is asked only
about the pairs they keep (`test/sql/region/plain_conjunct_below_region.test`). Several AI predicates
beside a plain one are folded all the same. The pull-up hands a join's condition back as one conjunction
(`ai_filter(a.x, c.y) AND a.k + c.h > 2`), which is no AI tree as a whole, and the AI predicates on single
tables arrive as conjuncts of their own beside it. The fold counts the AI predicate inside such a
conjunction with the ones beside it and takes them all, one conjunct at a time. Counted apart, the pair
predicate was taken for part of the relational remainder and placed *below* the node, where it was asked
for every pair the plain predicate kept before any cheaper predicate had removed a row: 86 calls for a
query whose plan as written makes 30, and 6 once folded. And a filter of plain predicates between an AI
filter and a join does not hide the join from the region stage: the rows it keeps are still the join's
duplicates.

**An AI call inside an aggregate is placed like a projection's.** `GROUP BY ai_classify(x)`,
`sum(CASE WHEN ai_filter(x) THEN 1 ELSE 0 END)` and `count(*) FILTER (WHERE ai_filter(x))` keep the call
inside the aggregate operator: the projection that computes it, for every input row, only appears in the
physical plan. The region stage therefore takes the calls out of the aggregate's keys, arguments and
FILTER clauses itself, under the same rule as for a projection: only a call the aggregate evaluates on
every row (the first WHEN of a CASE, the first argument of a COALESCE; never a later branch or a
fallback, which run for some of the rows only: `test/sql/functions/coalesce_fallback_laziness.test`).
In a filter the later operands of an AND or OR are such positions too (`a.k < c.k OR ai_filter(a.x, c.y)`
asks the model about the pairs the comparison leaves open): `test/sql/region/lazy_call_positions.test`.
A conjunct that ties a call to a plain condition is no leaf of the node that orders a filter's
predicates, and it is tested before that node, for every row: its plain part often decides most rows
without a call, and a cast in it fails the query whatever the model answers to the other predicates
(`test/sql/optimizer/mixed_condition_before_node.test`). The 6,000 rows of a table with 10 distinct
texts are then folded before anything is asked, and over a join the region folds the joined rows, where
the call used to meet each of them through the local cache. The test is
`test/sql/region/aggregate_ai_calls.test`.

**Pull-up is the inverse of push-down.** DuckDB pushes a cheap predicate as low as it legally can;
an AI predicate costs a call per distinct input, so stage 2 lifts it as high as it legally can. The
walk is bottom-up and knows nothing about query shapes, only one commutation law per operator: a
filter on the columns of one input moves above a filter, a projection (routing its columns through,
appending a passthrough column when the consumers above tolerate it), a cross product, an UNNEST
(it repeats its input's columns per element), the preserved side of a join (both sides of INNER; the left of SEMI, ANTI, LEFT, SINGLE, MARK; the right
of RIGHT, RIGHT_SEMI, RIGHT_ANTI), and a CTE node's main query; it stops at aggregates, limits,
sorts, set operations, windows and a CTE body. It also stops below any operator that asks the model
itself, such as a projection computing `ai_complete(...)` or `ai_agg(...)`: that operator is asked for every row that
reaches it, so a predicate lifted above it trades its own calls for the operator's (SWAN 2.0
football-02, a birth-year filter under a height question: 406 calls -> 245). Lifting through any
other preserving operator never adds a call (the output projected onto the predicate's columns is a
subset of its input), so the only
question is where the lift stops paying: the predicate settles directly above the highest operator
it crossed that can remove rows of its input (inner, semi and anti joins, a filter with relational
conjuncts, an UNNEST, which drops a row whose list is empty or NULL), and goes back exactly where it was if it crossed none. Predicates settling at one site
share one filter, so the fold stage sees them together. This is what makes `IN (SELECT ...)` and
`EXISTS` work: DuckDB plans them as semi joins above the scan and pushes the AI predicate under
them; the law for a semi join lifts it back above (SWAN 2.0 football-16: 296 calls -> 22).

**Speculative pre-filter.** When the pull-up lifts a predicate above a join it leaves a copy at the
leaf that only *prunes*, and only from what is already known: a row whose verdict the cache already
holds as false is dropped before the join; every other row passes through unevaluated to the lifted
predicate, which is complete on its own. The copy makes no model call, no prediction and no
embedding, so it costs nothing and cannot change the answer. `ai_speculative` switches it off for
parity runs.

**A consumer that ignores duplicates needs no fan-out.** A plain DISTINCT, or an aggregate whose
functions are all DISTINCT-qualified, `min`, `max`, `bool_and` or `bool_or`, sees only the *set* of its
input rows. When everything it reads comes from one side of a join, the other side matters only through
whether a match exists. An inner equi-join then becomes a semi join, so its fan-out is never produced.
A factor graph runs that side existentially, as it does under `EXISTS`: each of its rows asks until its
first surviving tuple (`SELECT DISTINCT a.x FROM a, c WHERE ai_filter(...)` over 10 x 20 distinct
inputs on the mock: 200 calls -> 41). A consumer that counts rows (`count(*)`, `sum`) or reads both
sides keeps every pair, and so does `max(x, n)`: the n largest values come back with their copies, so
it is `max` in name only (`test/sql/optimizer/topn_aggregates_keep_duplicates.test`). The test is
`test/sql/factor_join/existential_consumer.test`.

**An aggregate over a factor graph weighs tuples, it does not read copies.** The graph holds one
representative per distinct row of a side and how often it occurs, so a surviving tuple stands for the
product of its members' counts. For an aggregate (or a plain DISTINCT) above it, through projections,
filters and regions, the graph emits each distinct tuple *once*, and where an aggregate counts copies,
with that multiplicity as a column. The aggregate that reads it is the query's own, with one change:
each row goes into a fresh state, and that state is combined into the group's `weight` times, the step
DuckDB's eager aggregation uses for a join's multiplicity. State, arithmetic and result type are
therefore the plain aggregate's: a DECIMAL sum stays exact, an average divides as it always does, and a
state DuckDB hands to an operator above (the finest grouping of a ROLLUP, an aggregate it placed below
a relational join) is still that aggregate's state. One input is read wider: DuckDB adds up a value it
stores in 16 bits (a SMALLINT, a DECIMAL of up to four digits) in 64 bits, enough for any number of
rows and not for every multiplicity, so a sum or an average over one takes it as a BIGINT or as a
DECIMAL of eighteen digits, with the same result type. `count`, `sum` and `avg` of every type they accept,
`count_if` and the variance family are weighted, and so are the aggregates whose states merge without a
repeat count of their own (covariance, correlation and the regression family, skewness, kurtosis, the
compensated sums, `product`, `bit_xor`): DuckDB reaches a count of n by merging a state with itself,
log n times. `min`, `max`, DISTINCT aggregates, `any_value`, `arg_max`, `bit_or` and their kin read the
tuples as they are, since a copy cannot change them. One aggregate with no such form (`list`,
`string_agg`, `median`, the top-n `max(x, n)`) keeps the expanded rows for the whole operator, and so
does every consumer that wants rows (a window, DISTINCT ON). Seven aliases of a table of 256 identical
rows, chained by six predicates, count 256^7 rows and sum a column over them from six calls and one
emitted tuple; a count past BIGINT is an error, not a wrapped number. The tests are
`aggregate_multiplicity.test`, `aggregate_weighted_forms.test`, `aggregate_narrow_accumulators.test` and,
for the answers of every aggregate kind over every plan shape, `aggregate_parity_grid.test`, all in
`test/sql/factor_join/`.

**Several aggregates may share one join.** For `count(*), count(DISTINCT a.x)` DuckDB computes the join
once, into a shared intermediate, and gives each aggregate a reader of its own: a grouping on `x` for the
DISTINCT one, a plain aggregate for the other. A graph under that intermediate has no single consumer,
so the two rules above read all the readers together and give the graph what every one of them can live
with. If each reads the set of its rows and all of them read one side, that side is existential
(`count(DISTINCT a.x), min(a.k)` over 10 x 20 distinct inputs on the mock, one request at a time:
200 calls -> 12, what `count(DISTINCT a.x)` alone costs). If each ignores copies, one row per distinct
tuple goes in. If one counts copies, the multiplicity becomes one more column of the intermediate and
that reader's aggregates take it. If one wants the rows, nothing changes. The same holds for a CTE the
query declares MATERIALIZED when AI CTEs are not inlined. The test is
`test/sql/factor_join/aggregates_sharing_a_join.test`.

**`ai_agg` reads the list it is given.** Its argument is a multiset the query built (`list(x)`), so an
item that occurs twice is sent twice, also when a join made the copies: whether repeats matter is the
instruction's business, and `list(DISTINCT x)` asks for each item once. No rewrite removes them
(`test/sql/functions/ai_agg_takes_duplicates.test`).

---

## 4. Run time: the order is decided per row

Nothing in the plan fixes which predicate runs first. The node carries the tree; the operator that
holds it chooses, per input, which leaf to ask next, so the expensive calls short-circuit as early as
the data allows.

* **In a region**, each row picks its next leaf by a minimum-expected-cost search over the tree,
  using the leaf's predicted pass rate and its prompt cost: exact (a dynamic program over the tree's
  three-valued states, under leaf independence) for trees of up to 12 leaves, a greedy rank descent
  for wider ones. An input whose answer is already
  on its way costs the row nothing, so the search prefers waiting for it over opening another leaf.
  A leaf is asked only for the distinct inputs that some still-undecided row needs; each input is
  sent on its own, and the verdict re-decides every row that shares it the moment it lands. Where
  every row of a join fan-out fails the first leaf, the second leaf is never asked.
* **In a factor graph**, the scheduler picks the next member to check from the pass rates it has
  observed so far in the query, preferring checks whose failure cancels the most pairs. A per-side
  check tends to go first: one failed member removes every pair it would have formed. Pairs are asked
  from the chosen parent member's cursor over its live, confirmed partners (each member's cursor starts
  at a different partner, so a batch spreads over the child side), and a member's child edges open one
  at a time, most lethal first. Within a pair, the leaves run in the node's order and stop at the first
  false answer. Selection costs O(members) per batch, so the domain's size never shows in the scheduler.
* **A LIMIT stops the operator, not the scan.** Once the region or graph has confirmed enough
  passing rows for the pushed `LIMIT k` (counted by fan-out, so k *output* rows), it stops asking.
  The region serves the LIMIT row by row (below) and hands on the first k rows that pass in input order;
  a filter's only predicate becomes a region of one predicate for it. A LIMIT above a plain DISTINCT reaches the
  region as "k distinct passing tuples" over the DISTINCT's columns (mapped down through the
  projections), so `SELECT DISTINCT name ... WHERE ai_filter(...) LIMIT 5` stops after five names.
  Above a semantic join it reaches the factor graph the same way: the graph counts the distinct values
  of the DISTINCT's key columns among its confirmed tuples, so `SELECT DISTINCT a.x FROM a, c WHERE
  ai_filter(...) LIMIT 3` stops a few waves after its third row (1,200 distinct pairs on the mock: about
  190 calls -> about 23, both moving with the timing; with one request at a time, 76 -> 5). A GROUP BY
  that computes no aggregate is the same set and is treated alike. Both count the DISTINCT's rows as
  DuckDB groups them, by value: `-0.0` and `0.0` are one row, and two different values are two rows
  whatever their hash (`test/sql/limit/distinct_limit_value_equality.test`).
* **Rows leave the region as they are decided.** Without a LIMIT the region does not wait for its
  whole input to be decided: once every input is known it puts every remaining call in flight and
  hands rows out in input order as their verdicts land. A consumer that stops early -- a LIMIT the
  push-down cannot place, say above an inner join or a UNION -- ends the query with the calls still
  queued behind the pool never made.
* **The request pool is the bound.** With the calls fixed, a query's latency is roughly its calls
  times the mean call latency divided by `ai_concurrency`. Sending each input as soon as it is known
  only matters where the pool would otherwise sit idle; the largest benchmark queries keep it full.
* **Errors travel like verdicts.** An error raised while evaluating an input — a wrapper that cannot
  read the answer, a prompt expression that fails — is carried back to the query and fails it, exactly
  as the per-row evaluation would. No worker thread drops an error, and none lets one escape.
* **A missing answer is `NULL`, never `false`.** A call that fails after its retries yields a NULL verdict
  on every path — scalar, region and factor graph — so a filter drops the row, `NOT` never passes it, and
  a wrapper such as `IS NULL` is evaluated over the missing answer. `ai_usage()` counts it in `failed_calls`.
* **A missing input is not a missing prompt, on any path.** A prompt joined from several inputs is asked as
  long as one of them is there. The prompt's columns also ride along as arguments of the call, and for a
  function with the default NULL handling DuckDB answers NULL for a whole chunk, without calling it, when
  an argument arrives as one constant NULL: one side of a nested-loop join does, so
  `a LEFT JOIN c ON ai_filter(a.x || c.y)` would lose every pair with one input missing. A call whose prompt
  can outlive a missing input therefore declares that it handles NULLs itself, and so does the folded node,
  which reads a NULL per leaf. A call whose prompt is NULL whenever a column is (a bare column) keeps the
  default. `test/sql/functions/null_prompt_constant_inputs.test` pins it per join type and function.

**Selectivity is learned, not assumed.** A tree with one leaf has nothing to order, so it embeds
nothing and records no training example; the model is consulted and trained only where a prediction
can change behaviour (two or more leaves, or a speculative gate). The region's predictions come from a
small model trained in-process on the verdicts the query itself produces: one full-batch gradient step over the most
recent 256 verdicts every 3 × `ai_concurrency` calls. The cadence is what decides how early the order
follows the model: stepping more often orders rows on too few labels, stepping less often learns only
after most rows are decided. Its feature for a leaf is the embedding of the
predicate text, the embedding of the row's input, and their cosine; text inputs use a sentence
encoder, image inputs a CLIP dual encoder so that an `ai_image` predicate is compared with its image
in one joint space. Every training step makes the stored predictions stale; before the rows a landed
verdict re-decides are decided, their open inputs are re-predicted in one blocked forward pass per leaf
rather than one pass each, and since a leaf's inputs share the predicate half of the feature, the first
layer's product with that half is formed once per pass. The arithmetic per input is the same sequence as a
lone pass, so the predictions are identical; only the cost changes (on the heaviest benchmark queries, half
the time it took). A query starts cold — the first rows are ordered by cost alone — and warms as its
own verdicts land: the region ingests in slices, and while it is cold it sends a predicate's inputs
only once a concurrency-wide batch of them is pending, and before deciding the next slice it waits for
the calls already out. Once every leaf has a batch of verdicts, everything is sent as soon as it is
known. The model is process-global and keeps training
across queries; the predicate text being part of the feature is what lets it generalise across
predicates rather than forget.

**The model ranks the inputs; the leaf's own verdicts set its level** (`ai_leaf_prior`, default
`calibrated`). The model separates leaves poorly: in SWAN 2.0 superhero-08 it predicted 0.37–0.49 for
one leaf and 0.37–0.54 for another whose pass rates are 0.45 and 0.20, and a leaf's mean prediction
swung between 0.47 and 0.91 from one training step to the next, so the search asked the wrong leaf
first for the whole query. The pass rate a leaf has shown in the query is the better level, but alone
it throws away the model's ranking of inputs within the leaf, which pays where pass rates are close.
So the order uses the model's prediction with its logit shifted toward the observed rate: by
w · (logit((passes + 1) / (landed + 2)) − the mean logit the leaf was asked at), with
w = landed / (landed + 20), so the shift grows with the evidence and is zero before the first verdict.
The shift is measured against the predictions at ask time, so a model that has moved since is over- or
under-corrected; re-predicting the answered inputs after every training step measured worse (−1.4% calls
against −2.2% on SWAN 2.0's 31 multi-leaf queries). The speculative gate keeps the model's own estimate,
and the per-row batch is ordered the same way. `mlp` orders by the model alone.

**A queued call is not a committed one** (`ai_leaf_lookahead`, default 1). A warm region used to hand
every pending input to the request pool at once: in superhero-08 it queued one leaf for 399 rows within
0.3 s of warming, 538 calls behind a 20-wide pool, and the estimates that improved over the next seconds
could change none of them. With lookahead k, at most k × `ai_concurrency` calls are outstanding, and the
rows behind a pending input are re-decided just before it is submitted: a row may be finished by a verdict
that landed meanwhile, move to another leaf, or keep this one. Each input is re-decided at most once per
dispatch, so the loop ends; afterwards either a call is outstanding or nothing is pending. The pool stays
full, so latency does not grow. The flush at the end of the input is bounded the same way; the cold gate,
the LIMIT waves and the per-row batch are unchanged. 0 submits everything at once, as before.

Neither changes a result: both choose only which leaf a row asks next and when, and a row's value is
still the tree's Kleene value over the verdicts it asked for. On SWAN 2.0 together they cut calls by 2.2%
and wall time by 3%, with no query worse and identical rows on 31 of 31 (replayed offline from a fixed
cache, three runs per arm); the parity test is `test/sql/region/leaf_ordering.test`.

**A short, boundable cold phase** (`ai_leaf_slice_rows`, `ai_leaf_cold_slices`). While the region
is cold, each slice's rows choose their first leaf before any verdict of theirs can teach the order, so the
slice size is how many rows commit blind. With 100-row slices this commitment is most of what
is left: replaying SWAN 2.0's traces offline, it explains about 610 of the 800 calls between the region and
an idealised dispatcher that re-decides at every submission, and 20-row slices (one `ai_concurrency`-wide
batch, the default) recover it. A smaller slice can stall, though. A cold slice waits for the calls already out, and
the region stays cold until every leaf has a batch of verdicts; a leaf that is always asked last can stay
below that for the whole query (california_schools-11's last leaf, pass rate 0.93, is asked about 7 times),
so 563 rows became 28 sequential rounds and the query took 4× as long. `ai_leaf_cold_slices = k` declares
the region warm after k slices, whatever the leaves have seen; the default is `1`: one slice commits blind, then the
model orders the rest. `0` leaves the cold phase unbounded.

A region below a LIMIT that the push-down could not place in it (EXPLAIN: `Unpushed Limit Above: true`, e.g. a
DISTINCT on a computed key) feeds a consumer that may stop early. Served leaf by leaf, such a region runs ahead of
that consumer: the pool goes to the first leaf of new rows while the second leaf of rows that have already passed
waits. So there the region serves its pending calls in row order, cold or warm: a free slot goes to the earliest
waiting row, whatever its leaf, so rows are asked in the order the source hands them out (california_schools-28,
`DISTINCT substr(...) ... LIMIT 5`: the same 154 calls in 14 s instead of 24 s; a synthetic LIMIT 5 over two
filters: about 120 calls instead of about 380). They are not answered in that order: the pool stays full, and
while the region still ingests its input, or an early row waits for its answer, every slot that frees goes to a
later row. So when the consumer stops, the calls asked for nothing are the ones in flight, which the bounded
dispatch caps, and the ones already answered for rows it never reads. While the input comes in the consumer
reads nothing and the pool is refilled between slices, so on a slow machine those reach a pool's worth per
slice; while an early row waits there is no such cap (the synthetic LIMIT 5: 37 of its 119 calls are for rows
after the fifth passer, at least 17 of them answered before the stop; with one 300 ms answer on its first row and
5 ms on the rest, about 860 of 950; on a loaded machine, where the ingestion is slower, up to about 700). The flag
is set by the LIMIT push-down pass, so with `ai_limit = false` no region carries it; with `ai_leaf_lookahead = 0`
there is no slot to hand out, and the region keeps its cold gate under such a LIMIT instead. With the row order
there is no cold gate: a cold slice that waited for the calls out would ask a round of rows before the consumer
read any (an unbounded cold phase: about 400 calls for that LIMIT 5). Like the ordering above, none of these
settings changes a result.

A LIMIT that IS in the region (EXPLAIN: `Limit: k`, `Limit Served: by row`) is served the same way, and there the
region counts the passers itself. In waves, one predicate at a time, a row that had passed its first predicate
waited until max(k, `ai_concurrency`) such rows had piled up, while the first predicate went on with new rows:
`rare AND common LIMIT 50` (one row in ten, four in five) made 1,200 calls where going through the rows in order
makes 663, on one slot as on twenty. By row, a free slot goes to the earliest waiting row whichever predicate it
needs, so on one slot the region makes exactly the calls of a row-by-row evaluation in the order the model finds.
A call's place in that queue is the earliest row waiting on it: a call that an earlier row comes to wait on, after
a later row has asked for it, moves up to the earlier row's place.

*Which rows.* The region stops when the decided prefix of its input holds k passers, and hands on those: the first
k rows that pass in input order. These are the rows one slot returns and the rows DuckDB's LIMIT takes from the plan
as written, whichever answers land first and whatever `ai_concurrency` is. (Stopping at the k-th answer to land
returned another k rows from run to run: a CTE read twice gave two different samples; the waves returned rows that
depended on the wave size.) Three rules follow. A row before which k passers are known is no part of the answer and
is never asked. A row that is needed whatever the open answers before it turn out to be -- fewer than k could pass
even if every undecided row did -- is asked at once. Any other row is asked only if the gate below lets it. Through
a DISTINCT the count is of distinct tuples, each at its first passing row, and a row whose tuple has passed on an
earlier row is not asked. `test/sql/limit/limit_first_rows.test` compares every shape with the first k rows of the
full answer, with answers that land out of order.

*The gate.* With more slots than the LIMIT needs, a row that may not be needed waits while the calls in flight for
the rows before it are expected to bring the passers still missing (each waiting row's chance from its answers so
far and the predicates' estimates), with a margin: expecting exactly what is missing is the fewest calls, and one
query in five then needs another round trip. The margin is the largest of three. Before the region's first answer
nothing is known about the pass rates and the estimate of one pass in two is a placeholder: 10, which for one
predicate opens twenty rows per row wanted and leaves about one chance in twenty of a second round trip if every
pass rate were equally likely. Once answers are in: 2, falling to 1 over the region's first ten answers. And luck,
which weighs most when few rows are missing: 1 + 0.5/sqrt(rows missing), so 1.5 for the last row and 1.1 with
twenty-five missing; this one does not fade, because every query ends with one row missing and the gate acts only
once the need is small against the pool. What counts is the time of the statement, not the moment the k-th row is
known: the region waits for every call in flight when it stops, so a call sent just before the last answer costs a
round trip of its own, and holding it back saves time as well as a call.

The weight of luck was 1 at first (a margin of 2 for the last row). It was halved after a replay of recorded
answers: 64 predicates of the five benchmarks with their recorded verdicts and response times, each in six random
row orders under LIMIT 1, 3, 5, 10 and 20, in a model of the dispatch that asks exactly the engine's calls on the
benchmark's own LIMIT queries. Half the weight asks 1.3 % fewer calls at the same mean statement time, and no luck
term at all 3.2 % fewer, with twice as many queries ending a tenth later. Where the margin starts after the first
answer (2, 1.5 or 1) changes nothing at any pool size, because the first round has filled the pool by then. Against
a pool that is always full the gate saves 6.7 % of the calls and 5 % of the time; main's waves ask 5.6 % fewer
calls than the gate and take 29 % longer.

*A slow call counts as a passer* (a region of one plain `ai_filter`). A model that reasons before it answers
reasons longer before it affirms: in the recorded answers the response time follows the completion tokens
(correlation 0.85 to 0.93), the slowest tenth of the answers is true twice as often as the rest, and where few
rows pass, the true answers take twice as long. The row that completes a LIMIT is therefore often the slow call in
flight, and every row sent while it is out is asked for nothing. So a call that has been running for more than 1.5
and at most 2.5 times the median response time of the latest answers has its rows taken off the count of rows
missing (several rows where one text serves several, distinct tuples not yet in the answer under a DISTINCT), and
with nothing missing beyond such calls the rows after them wait. Two bounds keep the rule safe where slow answers
are common for reasons of their own -- a cache that answers most calls at once (the median is then the cache's),
long inputs, stalled calls: a call counts for one median at most, and rows are held back on slow calls for 1.5
medians at a stretch at most, after which the calls behind the hold count no more; when either time runs out the
region looks at the held rows again whether or not an answer has landed. Without the bounds the rule shrinks the
pool to the rows missing and costs 30 %, 16 % and 12 % of the statement time in a model of those three; with them
the worst of eleven modelled conditions is 3 %. The rule keeps to a plain `ai_filter` that is not negated: a
negated or wrapped call, or a comparison of a classification or a score, passes on another answer than "true". On
SWAN 2.0's eight DISTINCT + LIMIT questions the rule alone asks 468 calls in 50.3 s where the gate without it asked
494 in 52.9 s; with the luck term halved as well, 453 in 50.8 s (main's waves: 440 in 57.9 s); the rows are the
same. `test/sql/limit/limit_slow_call.test` pins both rules with answer times set per row.

*One predicate.* `WHERE ai_filter(x) LIMIT k` used to keep the scalar call in the filter, which stopped at the k-th
passer with every slot busy until then; through a DISTINCT it was a region in waves of max(k, `ai_concurrency`)
inputs. It is now a region of one predicate served like the others (a negated call and a comparison of one call
included). On one slot it asks the rows up to the k-th passer and nothing else. Measured on the mock (twenty slots,
answers of 30 to 90 ms, pass rates of 5, 20, 50 and 90 %, LIMIT 1, 2, 5 and 20, twenty draws each, runs paired by
draw): the scalar call in the filter 68.2 calls and 261 ms a query; the region 63.1 and 243 ms, more than half an
answer slower in 5 % of the runs and faster in 36 %. The cold margin was chosen on the same grid with the luck term
still at full weight: a cold margin of 2 instead of 10 asked 60.0 calls where 10 asked 63.7, and was slower than
the filter in 22 % of the runs (39 % at LIMIT 1 and 2) where 10 was in 4 %: four rows opened for one wanted are too
few when one row in twenty passes. On 64 slots the cold margin of 10 was as fast as filling the pool and asked half
the calls at LIMIT 1 and 2.

*Several predicates.* Same grid over six pairs of predicates: 87.0 calls and 321 ms a query with every slot kept
busy, 75.2 and 309 ms with the gate. Against the waves, ten workloads of two and three predicates, five draws,
mean calls per query at twenty slots: LIMIT 1 101 -> 38, LIMIT 5 107 -> 66, LIMIT 20 226 -> 180, LIMIT 50 565 -> 407
(one slot: 20 -> 10, 56 -> 44, 226 -> 163, 565 -> 401). With one answer in ten ten times slower a LIMIT 20 takes
2.3 s instead of 8.3 s; handing on the first k rows to answer instead of the first k rows took 1.7 s there, and the
0.6 s is the wait for a slow answer that precedes the k-th passer. One shape keeps the waves: above a join
with a predicate on each of two tables, asking leaf by leaf answers the one-table predicates for several rows of
both tables before any pair, so each answer serves many pairs (200 x 200, LIMIT 20: 120 calls in waves, 172 by
row). `ai_leaf_lookahead = 0` keeps the waves everywhere (`test/sql/limit/limit_pushed_by_row.test`,
`test/sql/limit/limit_one_predicate.test`).

Measured on SWAN 2.0 against 100-row slices with an unbounded cold phase and lookahead 2, the defaults (20-row
slices, one cold slice, lookahead 1) cut calls by 4.0% and wall time by 6.0% at identical quality; on the hybrid
benchmark calls are unchanged and wall time is 3% lower; SemBench is identical per query (all replayed from the
fixed cache, converged to zero fresh prompts). The parity test is `test/sql/region/cold_slices_under_limit.test`;
the row order under a LIMIT is pinned by `test/sql/limit/limit_above_row_order.test`.

**A worked example.**

```sql
SELECT r.id FROM reviews r JOIN products p USING (product_id)
WHERE p.category = 'camera'
  AND ai_filter('mentions battery life: ' || r.text)
  AND ai_classify(r.text, ['positive', 'negative']) = 'negative'
LIMIT 10;
```

1. *Semi-join reduce*: `reviews` is reduced to the reviews of camera products before any call.
2. *Pull-up*: both AI predicates are lifted above the join; a speculative copy stays at `reviews`.
3. *Fold*: the two predicates become one node with two leaves — the `ai_filter`, and the
   `ai_classify` comparison whose wrapper (`= 'negative'`) is applied to the answer.
4. *Region*: the node is placed in a region above the join, with one dictionary per leaf keyed on
   `r.text`, so a review joined to several products is asked once.
5. *Limit*: the `LIMIT 10` is pushed into the region.
6. *Run time*: per review, the search asks the cheaper or more selective leaf first (cold: by cost;
   warm: by the model's pass rates); the other leaf is asked only for reviews that survived; the
   region stops once ten reviews have passed both.

---

## 5. Boundary rule: relational pruning must cross CTE boundaries

A materialised CTE is an optimisation barrier. DuckDB materialises any CTE referenced more than
once, and a semantic filter sealed inside one runs on its **full base table** no matter how
selective the outer query is. The default answer is to inline the CTE (`ai_inline_ai_ctes`); with
inlining off, the CTE stays materialised and *demand reduction* carries its readers' join keys into
the body instead, taking a demand only from a join side whose unmatched rows the join drops.
A body whose rows are numbered or cut off in arrival order (a window function, a LIMIT, a sample) is
never inlined: each reference would number or cut its own copy, and DuckDB's own decorrelation of a
subquery joins on such a number (`test/sql/optimizer/order_dependent_cte_not_inlined.test`).

Three distinct mechanisms must cross that boundary, and they are not interchangeable:

| mechanism | what it needs to cross | how |
|---|---|---|
| **relational predicate pushdown** — a predicate on the *same* relation as the AI filter | the predicate and the filter must be in one scope | inlining |
| **semi-join reduction** — pruning by a *neighbour's* keys | the reducer's cluster walk must see the join tree inside the CTE | the reducer descends into the main query, and below an AI *projection* whose key passes through it |
| **AI filter pull-up** — lifting the predicate above the row-removing operators | the pull-up walk must descend past the CTE node | the commutation law admits a CTE node's main query |

**Inlining is the boundary removal, not an optimisation in itself.** AI-bearing CTEs are marked
never-materialise in the pre-optimize hook so DuckDB's own inliner runs them at its natural
position. Re-running the inliner *after* the built-ins does not work: by then the plan is
specialised around the CTE shape.

**Pull-up may descend into a CTE's main query, never its body.** Lifting a predicate out of a body
that other references also read would silently drop the filter for those references.

**A lateral unnest must not copy the predicate it reads** (`ai_lateral_unnest`, default on). The
planner decorrelates `FROM s, LATERAL UNNEST(f(s.x))` into two CTEs: a domain of s's rows, and its
rows grouped on the columns f reads, joined back as domain ⋈ unnest(f(dedup)) on IS NOT DISTINCT
FROM. DuckDB's own rewriter turns that back into an UNNEST only when f is a bare column. Otherwise
the self-join stays, and once an AI CTE in s is inlined, its predicate is copied into the dedup
side. That copy joins the query only on f's columns, never on a key a reduction prunes by, so it
asks about every row of s: in agent_bench Q21 the joins leave 17 businesses and the query made 100
calls. The pre-optimize hook, before the inliner, rewrites the self-join into an UNNEST of f over
the domain. Each domain row matches exactly one dedup row, because the dedup groups the domain on
the very columns the join compares, so the rows are the same; the rewrite checks that pairing and
declines otherwise. It also declines a `LEFT JOIN LATERAL`, where an empty list keeps its row, and
`WITH ORDINALITY`, which an UNNEST expression doesn't number. With it, Q21 and Q23 make 17 and 51
calls, which is all the joins leave, and the pull-up can lift the predicate above the UNNEST, so a row
with nothing to unnest is never asked (Q24: 62 calls to 59). The test is `test/sql/semi_reduce/lateral_unnest_reduction.test`.
**A reducer copy stays in the scope of the CTEs it reads.** Because the reducer looks past a CTE into
its main query, one join cluster can hold leaves inside a CTE's scope and leaves outside it. A
reduction copies the reducing leaf into the reduced one, so a leaf that scans a CTE enclosing it
but not its neighbour is never copied there: outside the definition the scan is invalid ("Referenced
recursive CTE does not exist"). The planner's decorrelation of a
lateral join creates such CTEs. Skipping the reduction only leaves that neighbour unpruned by it.

**The reductions run toward the AI tables.** A table is reduced by a copy of its neighbour as that
neighbour is at that moment, so the order decides what reaches it: the reducer first reduces along the
join edges that lead toward a table with an AI stage, the farthest edges first, then the rest. A filter
two joins away then arrives with the neighbour's copy (SWAN 2.0 formula_1-22, a year filter on the races
behind the results: the driver predicate is asked 35 times, not 82). The test is
`test/sql/semi_reduce/far_filter_reaches_ai_leaf.test`.

**The reduction follows the key down to the predicate.** A SEMI above the AI predicate prunes rows
already paid for, so the reducer carries the join key down the reduced leaf until it is below the
predicate: through projections (a computed key is translated, not stopped at), through a GROUP BY or
DISTINCT on its grouping columns (pruning input rows whose group can't join prunes exactly those
groups), and into the input of a join inside the leaf that supplies the key, either side of an inner
join (swapping a key column for the one its equality condition equates it to) or the preserved side
of an outer, semi or anti join. A join key may itself be computed on either side
(`ON sp.book_id = 'bookid_' || REPLACE(r.purchase_id, ...)`), provided it reads one relation, can't
throw and isn't volatile: the SEMI evaluates it on rows the original join never sees. "Can't throw" is
DuckDB's own declaration per function, with two refinements: `+`, `-` and `*` are accepted (their only
failure is overflow), and a regular-expression call whose pattern, replacement and options are constants is
accepted after compiling the pattern and checking the replacement, since it can no longer fail on a row
(DuckDB clears the flag itself for `regexp_extract` but not for `regexp_replace`).

The reducer side is a COPY of the other leaf, run beside it, and so are the key sources of a CTE's
demand reduction and the row probe of a cross product. A copy returns the leaf's rows only if the leaf
returns the same rows on every run. A leaf that draws its rows is therefore never copied: one with a
volatile function, with a sample the query did not ask to repeat (`REPEATABLE`; DuckDB moves a SYSTEM
sample of a base table into the scan, which is asked too), with a LIMIT (it keeps whichever rows
arrive first), or with a top-N whose order leaves rows tied (one ordered by every column it returns
keeps the same rows on every run). `test/sql/optimizer/copy_of_drawn_rows.test`.

Nor is a scan copied unless a second scan of it is known to return what the first returns. A table is,
and a function that tells DuckDB so (`range`): DuckDB's own rule for a plan that may run twice ends
there. One more is taken as known, a reader of files (`read_text`, `read_csv`, `read_parquet`, ..) all
of whose files are plain files. A pipe is not one (`read_text('/dev/stdin')` with text piped in): it
hands its rows to whoever reads first, so the copy would take them from the query's own scan. Nor are
the process's own descriptors, whatever is behind them (`/dev/stdin`, `/dev/fd/N`): with a file
redirected in, two scans share one read position on macOS, and the second finds the end. The files
asked are the ones the scan resolved when it was bound, not the paths the query writes: DuckDB looks a
relative path up in `file_search_path`, expands `~`, a glob and a directory, and any of the files may
be a link, so `read_text('stdin')` is `/dev/stdin` under `file_search_path = '/dev'`. Any other table
function may be a stream a client hands in (an Arrow record batch reader is consumed by its first
scan). Nothing is reduced or probed by a copy of a scan that is not known to repeat, and a CTE over
one is not inlined into its readers.
`test/sql/optimizer/copy_of_input_read_once.test`.

---

## 6. Duplication safety

Plan duplication is routine — CTE inlining copies a body per reference, and the semi-join reducer
deep-copies a neighbour as its build side. `LogicalOperator::Copy` serialises and re-binds, so:

* **Binding must be idempotent.** Every bind function must be a no-op the second time; a bind that
  appends columns on each call shifts the argument layout the scalar functions infer from it.
* **Never duplicate an LLM predicate to serve a relational purpose.** The reducer needs only the
  neighbour's *keys*, so its build copy keeps the relational skeleton and neutralises AI
  predicates to `TRUE`. Semi-joining against the resulting superset is still result-preserving, so
  the stripping is allowed only where the copy stays a superset: under an inner or semi join, the
  preserved side of a one-sided join, a projection, filter, sort or plain DISTINCT. Below an anti
  join's excluded side, an outer join's null-extended side, an ASOF join's right side, a LIMIT, an
  aggregate or a window the copy could shrink, and that reducer is declined. An AI predicate is
  stripped wherever it sits: in a filter, and in the condition of a join, which is where the pull-up
  leaves a predicate over two tables. A copy that kept one asked every pair of the join on its own
  account, calls the real join then never needed when a cheaper predicate emptied it first: 126 calls
  for a query whose plan as written makes 6.
* **Positional maps are remapped by binding identity** whenever a rewrite reorders an operator's
  output, and the map may sit several operators above the one that was reshaped.
* **A mock that is more forgiving than the provider hides bugs.** Mock fidelity is a correctness
  feature; the in-process mock rejects malformed requests exactly as the provider would.

---

## 7. Caching and accounting

Three layers, each with one job:

* **Local cache** (in-process, query-scoped by default) — serves fan-out duplicates and repeated
  prompts within a query, which is what allows a duplicated subtree to agree with its original. Its key
  carries the endpoint with the model and prompt, so `SET ai_endpoint` never serves the previous
  endpoint's answers.
* **In-flight registry** — batches that *start* the same prompt concurrently share one request:
  a batch either owns a key or waits on its owner, issuing everything it owns before waiting on
  anything, which keeps it deadlock-free. Value-level dedup is the only layer that works here:
  DuckDB's common-subplan pass cannot merge volatile expressions, and every AI function is volatile.
* **Provider prefix cache** — explicit prompt caching at the provider. Operators only declare
  structure (`prefix`, expected reuse); the client owns the economics: when to spend a cache write,
  parking same-prefix calls until the write lands, re-priming after the provider's TTL, failing
  open. Caching changes cost, never answers, replay hits or tests. The client picks the API per request
  (`ai_api = auto`): Chat Completions for a plain request, the OpenAI Responses API for one that
  writes or reads a declared span, where the breakpoint rides on the last prefix block, an image
  included; through Chat Completions an image-ending prefix is never cached (measured), and a span
  written on one API is read on the same one. One breakpoint per
  request, after the longest prefix worth sharing. Three declarers: the factor graph (a pair
  prompt's member side), a region leaf over an image or a document (its leading input span, hinted
  with how many of the row's ai_filter leaves share it; another function's leaf is another span,
  its own system prompt and schema), and every ai_filter / ai_complete call's constant head (the
  instruction or few-shot text the prompt starts with, read at bind from the prompt expression),
  taken as the span instead of the input when it alone clears the minimum, shared by every row the
  declarer sees. The lifecycle also reads the provider's
  cached-token count back on every warm read: a zero re-primes the key once, a second zero gives it
  up, and three keys given up in a row switch splitting off for the process. The engine never
  reorders a prompt: the convention is the shared input first (an image before its instruction, a
  pair prompt's repeated side first), and a region declares only a span its prompt leads with. The
  write is spent on first sight only when the expected later reads, from the row's leaf order and
  predicted pass rates, exceed the price threshold (write − 1) / (1 − read): 0.28 at GPT-5.6's
  1.25x write and 0.1x read rates, both measured on our own calls.
  Every request asks the provider for explicit cache mode, so nothing outside the declared spans is
  written at the write price; with `ai_prefix_cache` off no cache fields are sent and the provider's
  own default applies, and an endpoint that rejects the fields (a 400 naming them) is detected once
  and served plain bodies from then on.
* **Recording proxy** (bench only) — replays recorded answers, cost and latency so experiments are free
  and reproducible. Model inference at temperature 0 is treated as deterministic, so one cache is the
  single source of answers and latencies for every system and every reported number is a replay of it;
  asking the provider afresh is a different experiment. Replayed latency reproduces the provider's load
  *at recording time*; the cleanest cross-system latency comparison records both systems back to back,
  per query, and the result tables state the recording dates where the systems were recorded on different
  days.

**Shared-verdict protocol (cross-engine benches).** Two engines agree on a verdict only if they key
the same recorded sample, so compared engines send byte-identical prompts, including any
answer-format instruction the other engine appends. `ai_debug_prompt_variant='plain'` is the
matching engine side; every other bench keeps the full envelope, which is what makes a verdict
reliable.

**TypeSafe System One backend (optional).** `ai_filter`, `ai_classify` and a bounded integer
`ai_score` can be answered by a TypeSafe Noul / Choice / Score instead of a chat completion (a Score
takes the rubric's levels, low to high, and answers the probability-weighted level, mapped back onto
the function's scale). The function only annotates its request; the client decides the route per
request, re-encodes the typed answer as the chat envelope, and keys the cache with a distinct
marker, so parsers, the folded node and the selectivity model are untouched. A folded node carries a
classification's categories, a score's exact range and the size of its criteria beside the baked prompt, so its
leaf annotates the request as the scalar does and reads nothing back out of the prompt text.

**Accounting rule:** report chat calls only (embeddings are latency, not the metric under study),
count true requests for any system being compared, and keep caches query-scoped so one query's
work can never subsidise the next.

---

## 8. What is configurable

Each plan stage has one setting: `ai_inline_ai_ctes` and `ai_lateral_unnest` (the pre-optimize hook), `ai_semi_reduce` (1),
`ai_pullup` and `ai_speculative` (2), `ai_reorder` (3, the fold and the run-time ordering it enables),
`ai_factorize` (4), `ai_join_factorize` (5) and `ai_limit` (0 and 6). Their purpose is the parity tests and
A/B runs; the defaults are the measured composition. Everything that was
measured to be right — the warm gate, the training cadence, the speculative gate, connection reuse —
is a constant in the code, not a knob. The ingest slice and the bound on the cold phase
(`ai_leaf_slice_rows`, `ai_leaf_cold_slices`, §4) are settings because they trade calls against latency. The remaining settings name the
endpoints, models, keys and concurrency of the LLM, embedding and TypeSafe backends. Where a
connection's requests go (endpoint, model, key, retries, prices, TLS) and every optimizer flag are per
connection, with `SET GLOBAL` for the process default; the request pool, the embedding client and the
local cache are process-wide. Two debug
settings stay: `ai_debug_log` (diagnostics per subsystem) and `ai_debug_prompt_variant` (the
cross-engine protocol above). The run-time order has two settings of its own, `ai_leaf_prior` and
`ai_leaf_lookahead` (§4), for the same parity and A/B purpose. The full list, with defaults and
environment variables, is [SETTINGS.md](SETTINGS.md).

---

## 9. Measured state

All numbers are the mean (± standard deviation) of three replays of the recorded runs in `aisql-bench/` on one
machine (a MacBook Air M5, 2026-12-12 to 2026-12-17; chat model `gpt-5.6-luna`): the cache proxy answering every call from the
one recorded store after its recorded response time, with no provider reachable, so each cell reproduces from the
store without a key (protocol: `aisql-bench/README.md`). Across the three, cost varied by less than $0.01 and
quality not at all except where shown. The Jev column routes ai_filter, ai_classify
and, on MOVIE, the bounded ai_score of q9/q10 to System One. SWAN's calls were recorded under `ai_api = auto`
(Chat Completions for a plain request, the Responses API for a prefix-cache write or warm read; SemBench one query
at a time). A latency is the recorded response times plus the system's own work on that machine, clocked the same
way for every system: from the moment it is handed the query, with its data loaded and its client built, to its
last row (`aisql-bench/timing.py`). The response
times in the store were recorded on different days for different systems, between 2026-09-23 and 2026-12-16, so a
latency column also compares the provider's load on those days. Quality, calls and cost are comparable throughout.

| benchmark | SWAN | SWAN + Jev (ai_filter/ai_classify on TypeSafe) | LOTUS / BlendSQL / Palimpzest / PLOP / Sema |
|---|---|---|---|
| SemBench MOVIE (10q) | **0.818**, 18,760 ± 0 calls, $2.24, 1,481 ± 0s | 0.795, 18,798 ± 1, **$0.39**, 456 ± 1s | LOTUS 0.780, 201,344 ± 1, $14.45, 10,544 ± 17s; BlendSQL 0.719 ± 0.000‡, 18,803 ± 1, $1.50, 947 ± 0s; Palimpzest 1.5.3 (Abacus optimizer) 0.756 ± 0.018‡, 68,456 ± 0, $12.82, 4,760 ± 2s; PLOP-DP 0.732 ± 0.027‡, 19,199 ± 4, $1.15, 1,638 ± 13s; Sema 0.751, 77,888 ± 0, $4.46, 3,179 ± 0s |
| SemBench ECOMM (14q) | **0.832**, 15,746 ± 0, $6.74, 1,218 ± 1s | 0.814, 15,732 ± 0, $5.77, 828 ± 0s | LOTUS 0.639, 17,804 ± 1, $6.41, 1,562 ± 8s; BlendSQL 0.773, 14,116 ± 0, $5.76, 980 ± 1s (Q12 and Q14 with qualified column names); Palimpzest 0.739, 18,194 ± 0, $13.40, 1,381 ± 7s (q14 is our program, SemBench wrote none; q12 assembles its JSON from two generated fields) |
| SemBench MMQA (11q) | 0.648, 16,540 ± 0, $2.41, 1,259 ± 1s | 0.599, 14,140 ± 0, $1.93, 1,003 ± 1s | LOTUS 0.679, 18,922 ± 0, $2.51, 1,368 ± 4s; BlendSQL 0.688, 30,554 ± 0, $4.09, 1,775 ± 0s; Palimpzest 0.687, 46,343 ± 0, $10.26, 3,231 ± 1s |
| agent_bench Q1–Q30 | **1.000**, 10,996 ± 1 calls, $0.28, 729 ± 1s | — | LOTUS 0.632*, 25,741 ± 0, $2.90, 1,786 ± 1s; BlendSQL 0.691*, 25,454 ± 0, $3.86, 2,076 ± 14s; Palimpzest 1.5.3 (Abacus optimizer) 0.735*, 25,777 ± 0, $4.79, 2,032 ± 1s; PLOP-DP (public Morrila fork) 1.000, 13,328 ± 1, $0.36, 888 ± 1s; Sema 0.672*, 245,857 ± 0, $20.40, 12,999 ± 33s |
| SWAN 2.0 (120q, 4 BIRD databases) | 0.777, **18,551 ± 12** calls, **$1.99**, **1,654 ± 2s** | — | LOTUS 0.752, 69,204 ± 0, $4.04, 3,997 ± 6s; BlendSQL 0.773, 30,723 ± 0, $2.59, 2,077 ± 2s; Palimpzest (Abacus optimizer) 0.778, 70,925 ± 0, $9.81, 5,166 ± 4s; PLOP-DP 0.697 ± 0.000, 25,636 ± 7, $1.11, 10,179 ± 4s; Sema 0.757, 57,005 ± 0, $3.05, 3,243 ± 9s |

Quality is each suite's own metric (F1 / ARI / row-multiset F1; agent_bench uses the deterministic
LIMIT-free PLOP ground truth, generated by the public fork's un-rewritten execution; the LIMITs that select a
semantic function's input, in Q15–Q19, Q25 and Q27–Q30, are ordered by key in every system's copy). PLOP
and Sema do not support images, so ECOMM and MMQA are not run for them; on SemBench BlendSQL runs the queries its
authors published (`aisql-bench/MOVIE/blendsql_queries/SOURCE.md`); BlendSQL's and Palimpzest's prompts are sent
as each writes them, with its built-in worked example. PLOP's, BlendSQL's and Palimpzest's SemBench and
agent_bench costs are the tokens of the answers the proxy returned to them at the model's list prices (input,
cached input, cache writes, output), the prices behind every other system's cost (the SWAN 2.0 rows and Sema's
are the harness meter's). ‡On MOVIE's
unordered LIMIT queries these systems return the first rows to arrive, so their quality varies between replays
(`aisql-bench/MOVIE/limit_draws.py`). *LOTUS's, BlendSQL's, Palimpzest's and Sema's
agent_bench quality is not like-for-like: SWAN and PLOP
consume the same recorded verdict per shared prompt, the others' verdicts are independent samples, and
where an answer hinges on a few judgments any disagreement scores 0; its calls, latency and cost are
comparable. Per-query tables: `aisql-bench/AGENTBENCH/results/agentbench_comparison_three_way.md`,
`aisql-bench/typesafe_comparison_20261120.md`, and `aisql-bench/compare.py SUITE` for the SemBench suites.
SWAN 2.0 is the benchmark in github.com/ZhaoFuheng/SWANBench: one AISQL query per question that every system
plans itself, with scaled and duplicated databases; its results folder holds every system's answers.
Its row is three replays, from the recorded store, of each system's fresh recording through an empty cache
(LOTUS and PLOP from the session of 2026-10-03; Palimpzest re-recorded on 2026-10-05, SWAN on 2026-10-23, the prompts its later defaults reach coming from its most recent earlier recording or added up to 2026-11-13; Sema recorded on 2026-11-26; BlendSQL 0.1.30 on 2026-12-16), so
the numbers reproduce; SWAN, BlendSQL, LOTUS, Palimpzest and Sema are at parity on quality (the model's verdicts
bound it: five fresh SWAN recordings scored 0.775 / 0.757 / 0.763 / 0.755 / 0.777, three earlier BlendSQL recordings
0.773 / 0.761 / 0.760, Palimpzest's two 0.769 / 0.766) and calls, cost and latency separate them.

---

## 10. What "clean" means here

A stage belongs in this pipeline only if it can state:

1. **its purpose** in terms of distinct prompts avoided;
2. **its invariant** — why it cannot change the result;
3. **its boundary behaviour** — what it does at a CTE, a projection, an aggregate;
4. **its test** — a parity assertion against the disabled stage, plus a call-count assertion that
   actually discriminates (a test that passes with the feature reverted guards nothing);
5. **its floor** — the plan as written. Parity compares rows, and a plan can return the right rows
   after asking the model three times as often. With one request in flight the optimized plan of a
   query asks no more than the plan with every stage off, beyond a first sample of each predicate
   (`test/sql/factor_join/calls_vs_plan_as_written.test`; both flaws quoted in §3 and §6 passed every
   parity test and were found by this count).
