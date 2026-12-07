//===----------------------------------------------------------------------===//
// ai_weighted_aggregates.hpp — an aggregate over rows that each stand for `weight` equal rows
//
// A factor graph holds one representative per distinct row of a side and how often it occurs. An aggregate
// above it does not need every copy of a surviving tuple: with the tuple's multiplicity as one more argument,
// count, sum and avg add a row `weight` times in one step. The weighted form is the query's own aggregate with a
// different way of taking a row in: each row goes into a fresh state of that aggregate, and the state is combined
// into the group's `weight` times (DuckDB's repeated combine, the step its own eager aggregation uses for a join's
// multiplicity). State layout, result type, FILTER clause and state export are the aggregate's own, so the
// arithmetic is the one the plain query has (a DECIMAL sum stays exact, an average divides as it always does) and
// an aggregate whose state DuckDB hands to an operator above (ROLLUP, an aggregate it pushed below a join) keeps
// producing that state.
//===----------------------------------------------------------------------===//
#pragma once

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

namespace duckdb {

class ClientContext;

//! Does `aggr` give the same result over the set of its input rows as over the multiset: a DISTINCT aggregate,
//! min / max of one argument (not the top-n form `max(x, n)`, which returns every copy), bool_and, bool_or.
bool AIAggregateIgnoresDuplicates(const BoundAggregateExpression &aggr);

//! The same when the rows keep their order: also bit_and, bit_or, any_value, first, last, arg_min, arg_max and
//! approx_count_distinct. Removing the copies of a row in place cannot change which value they pick; an operator
//! that reorders the rows (a join made SEMI) could, so the consumer rules that do that use the stricter test above.
bool AIAggregateIgnoresCopies(const BoundAggregateExpression &aggr);

//! Can `aggr` be computed from one row per distinct tuple and the tuple's multiplicity? count(*), count(x), sum
//! and avg (their combine takes a repeat count), and the aggregates whose states merge exactly, which DuckDB
//! repeats by doubling: the variance, covariance and regression families, skewness, kurtosis, the compensated
//! sums, product, bit_xor. Not with DISTINCT or ORDER BY.
bool AICanWeighAggregate(const BoundAggregateExpression &aggr);

//! `aggr` with `weight` (BIGINT: the number of equal rows a row stands for) as its last argument. Same result
//! type, alias, FILTER and export mode; requires AICanWeighAggregate(aggr).
unique_ptr<Expression> AIWeighAggregate(ClientContext &context, const BoundAggregateExpression &aggr,
                                        unique_ptr<Expression> weight);

} // namespace duckdb
