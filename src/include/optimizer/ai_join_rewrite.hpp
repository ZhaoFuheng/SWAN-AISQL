//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/ai_group_join_rewrite.hpp
//
// Stage 2 group-join (opt-in via DUCKDB_AI_GROUP_JOIN). The Stage-1 AIRegionRewrite places a LogicalAIRegion
// ABOVE a join, so the join materializes its full N*M fan-out and the region SINKS all of it just to dedup the
// AI call down to the distinct inputs. When the region's AI call reads columns from only ONE side S of the join
// (an INNER join or cross product), this pass PUSHES the region down through the join onto S:
//     Region[ Join(L, R) ]   (AI key columns ⊆ L)   ->   Join( Region[L], R )
// The region now folds/evaluates the AI over S's rows (already reduced to the surviving join keys by the
// Yannakakis semi-join reducer, which runs earlier and is purely relational -- no AI in the reduction), then the
// join fans the single appended result column out to every output row. Same LLM calls as Stage 1 (both dedup to
// the surviving distinct keys), identical results, but the region buffers |S| rows instead of the whole fan-out.
// A cross product has no key to reduce S by, and keeps every row of S only where its other input has a row: there
// S's rows pass a gate first, which a one-row probe of the other input opens (TryPushBelowJoin).
// Multi-side keys (the AI call reads both sides) keep the Stage-1 region above the join.
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <unordered_set>

namespace duckdb {

class AIJoinRewrite {
public:
	explicit AIJoinRewrite(Optimizer &optimizer) : optimizer(optimizer) {
	}
	unique_ptr<LogicalOperator> Optimize(unique_ptr<LogicalOperator> op);

private:
	Optimizer &optimizer;
	//! ai_join_factorize mode: 'pushdown' or 'factor' (off early-outs in Optimize).
	bool factor_mode = false;

	//! Depth-first; after processing children, try to push a single-side-key LogicalAIRegion below its join.
	//! `root` is the plan root, used to rebind consumers of the region's result column after a push.
	void Rewrite(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root);
	//! If `op` is a LogicalAIRegion above an INNER join / cross product (directly or through one projection)
	//! whose AI call reads columns from exactly one side, push the region onto that side (the projection's
	//! expressions are inlined into the call; consumers are rebound through the projection). No-op otherwise.
	void TryPushBelowJoin(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root);
	//! The probe that opens the gate of a side below a cross product: SELECT true FROM <copy> LIMIT 1 over a copy
	//! of `other` (the join's other input) kept to its relational skeleton, so finding the row makes no model
	//! call. Null where no copy can stand for `other` (a draw, an AI call outside a filter).
	unique_ptr<LogicalOperator> BuildRowProbe(unique_ptr<LogicalOperator> &other);
	//! `input` behind its gate: its rows, under its own column bindings, where `probe` returns a row and none
	//! where it returns none.
	unique_ptr<LogicalOperator> GateByRowProbe(unique_ptr<LogicalOperator> input, unique_ptr<LogicalOperator> probe);
	//! Is the join input `side` behind a gate already (below the regions pushed onto it before)?
	bool SideIsGated(const LogicalOperator &side) const;
	//! The gates this pass has built.
	std::unordered_set<const LogicalOperator *> row_gates;
	//! Filter(#region) over a folded region over a chain of cross products and INNER equi-joins -> one factor
	//! graph over the chain's base sides; the joins' equalities become exact (call-free) edges. Under an
	//! aggregate, a DISTINCT or a MARK join the chain may also hold plain predicates between two sides (a
	//! filter of them, a join condition that is no equality): they become the graph's pair filters. `root` is
	//! the plan root, for the consumer above and for the positional maps of operators above the replaced
	//! filter. False leaves `op` untouched.
	bool TryFactorGraph(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root);
	void TryMarkExistential(LogicalOperator &op);
	//! The duplicate-insensitive consumer of SemiConvertSweep above a FACTOR GRAPH: when everything it reads comes
	//! from one side of the graph, that side is tagged existential (each of its members stops at its first
	//! confirmed tuple), as a MARK join tags it. Called on the way up, once the graphs below `consumer` exist.
	void TryMarkExistentialForConsumer(LogicalOperator &consumer);
	//! An aggregate (or a plain DISTINCT) above a factor graph, through projections, filters and regions: the
	//! graph emits each distinct surviving tuple once, and where count / sum / avg read the copies, with its
	//! multiplicity as a column that their weighted forms take (ai_weighted_aggregates.hpp). Declined as a whole
	//! when one aggregate needs every copy and has no weighted form.
	void TryWeighConsumer(LogicalOperator &consumer);
	//! The same for a graph that feeds a materialized CTE, where the consumers are the CTE's readers (DuckDB
	//! plans `count(*), count(DISTINCT x)` that way): the graph gets what all of them can live with, an
	//! existential side, one row per distinct tuple, or the multiplicity as one more column of the CTE.
	void TryWeighCTEReaders(LogicalOperator &op);
	//! Depth-first sweep for duplicate-insensitive consumers (DISTINCT / min/max/DISTINCT-agg GROUP BY) whose
	//! whole input derives from ONE side of an INNER join below: converts the join to (RIGHT_)SEMI so the
	//! fan-out is never produced and the expand disappears (each kept-side row flows exactly once).
	void SemiConvertSweep(LogicalOperator &op);
	bool TrySemiConvertForConsumer(LogicalOperator &consumer);
	//! Whether SemiConvertSweep changed a join (the plan's types then need one re-resolve).
	bool semi_converted = false;
};

} // namespace duckdb
