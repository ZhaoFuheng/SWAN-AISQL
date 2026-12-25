//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/ai_limit_pushdown.hpp
//
// Push a plain LIMIT k that sits directly above an AI boolean-tree filter INTO the ai_function_with_embed
// node (building it from the raw ai_filter / ai_classify=,IN / ai_score-compare / ai_complete= leaves if
// needed), so it stops making LLM calls once k rows pass instead of evaluating the whole scan. Sound
// because the LIMIT keeps only k rows, so the still-unevaluated rows can stay false -- but ONLY when the
// node decides the whole filter: a predicate left above the node would filter below k, so the push is
// skipped unless the node is the sole filter predicate. An ORDER BY ... LIMIT (a LogicalTopN) whose keys read
// no model answer is served too, by sorting the rows before they are asked about (TryOrderedLimit); one whose
// keys read a model answer needs every row scored and is left alone. Gated by ai_limit.
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
class LogicalAIRegion;
class LogicalProjection;

//! The filter an `ORDER BY keys LIMIT k` (a TOP_N) keeps the first rows of: the operator below the top-N through
//! row-preserving projections, when that is a FILTER. `keys` are then its sort keys, rewritten through those
//! projections (collected in `projections`, top down) to read the filter's input. Null when
//! AILimitPushdown::TryOrderedLimit has no use for the top-N: there is no such filter, a key reads a model answer,
//! draws a value or can raise an error, one of the projections draws a value, or ai_leaf_lookahead = 0.
optional_ptr<LogicalOperator> AIOrderedLimitFilter(LogicalOperator &top_n_op, vector<unique_ptr<Expression>> &keys,
                                                   vector<reference<LogicalProjection>> *projections = nullptr);

class AILimitPushdown {
public:
	explicit AILimitPushdown(Optimizer &optimizer) : optimizer(optimizer) {
	}
	unique_ptr<LogicalOperator> Optimize(unique_ptr<LogicalOperator> op);

private:
	Optimizer &optimizer;

	//! Depth-first; for each plain constant LIMIT k (offset 0) over row-preserving projections above an
	//! ai_filter tree, push k into the filter's ai_function_with_embed node.
	void Visit(unique_ptr<LogicalOperator> &op);
	//! Ensure the filter has an ai_function_with_embed node (build one from raw ai_filters if needed) and
	//! set its LIMIT to k. Returns true if applied.
	bool ApplyLimit(LogicalOperator &filter_op, int64_t k);
	//! Stage-3 shape (Filter[colref] -> Region[call]): push k into the AI region below the filter -- its
	//! count-weighted Sink early-stop stops after k passing rows, broadcasting the rest false. A scalar call
	//! is converted to the combined node first (only the node path early-stops). Returns true if applied.
	bool ApplyLimitToRegion(LogicalOperator &filter_op, int64_t k);
	//! One combined ai_function_with_embed node over the given AI boolean predicates (ANDed); null if any
	//! predicate is not a convertible AI tree or binding fails.
	unique_ptr<Expression> BuildCombinedNode(const vector<Expression *> &exprs);
	//! A LIMIT k sitting directly above an OUTER join: push k into the AI filter on the join's PRESERVED
	//! side (through row-preserving projections). Sound because every preserved-side row yields >=1 join
	//! output row, so k passers there produce >=k output rows. Inner / semi / anti joins preserve no side
	//! (a passer can produce 0 output rows) and are left untouched. Returns true if applied.
	bool TryPushBelowPreservingJoin(LogicalOperator &join_op, int64_t k);
	//! Cap the AI-bearing side of a CROSS PRODUCT with its own LIMIT k.
	bool TryPushBelowCrossProduct(LogicalOperator &cross_op, int64_t k);
	//! A LIMIT k over a plain DISTINCT, or over a GROUP BY that computes no aggregate (through row-preserving
	//! projections), over Filter[colref] -> Region or over a factor graph: push k down as "k DISTINCT passing
	//! tuples" over the DISTINCT's columns, mapped to the region's child columns (the graph's side columns)
	//! through the projections (a column must survive them unchanged, or through DuckDB's injective
	//! compress/decompress wrappers). Sound because any k distinct passers are a valid answer to an unordered
	//! DISTINCT ... LIMIT k, exactly as any k passers are for a plain LIMIT k.
	bool TryPushThroughDistinct(LogicalOperator &distinct_op, int64_t k);
	//! ORDER BY <plain keys> LIMIT k (a TOP_N) over the filter of a region's result: sort the region's input by
	//! the keys and give the region LIMIT k + offset in input order, so it asks about the rows in key order and
	//! stops at the last one the top-N needs. Returns true if applied.
	bool TryOrderedLimit(LogicalOperator &top_n_op);
	//! One node for the whole of `predicate`, an expression around the result of `region`'s call (NOT #r,
	//! #r = 'red'): what the region must evaluate before it can count passing rows. Null when it cannot be built.
	unique_ptr<Expression> WholePredicateNode(const Expression &predicate, const LogicalAIRegion &region);
	//! Flag every region below a LIMIT that has no limit of its own (LogicalAIRegion::under_limit).
	static void MarkUnderLimit(LogicalOperator &op);
	//! Bind an ai_function_with_embed(tree_str, prompts.., preds.., inputs..) call. Null on bind failure.
	unique_ptr<Expression> BuildNode(vector<unique_ptr<Expression>> args);
};

} // namespace duckdb
