//===----------------------------------------------------------------------===//
// plan/logical_ai_factor_graph.hpp — the n-ary factorized semantic join
//
// Generalizes the 2-way factor join to a FACTOR GRAPH over k join sides: one dictionary of
// distinct rows + counts per side, the conjunctive folded AI node split by column reads into
// unary leaves (attached to one side) and binary leaves (edges between two sides). Evaluation
// prunes factorized: unary leaves run over each side's distinct members first (a false member is
// deleted before any tuple containing it exists), then edges run over the SURVIVING pair domains
// in ascending-size order with backward cascade (a member with no passing partner on an incident
// edge dies, shrinking the edges not yet evaluated). Only surviving tuples are enumerated,
// expanded by count products — the k-way cross product is never materialized.
//
// The rewrite replaces  Filter(#r) -> AIRegion(folded node) -> CrossProduct chain(S0..Sk-1)
// with this operator, exposing the same bindings the filter saw (combined side bindings +
// (result_index, 0) as a constant-true BOOLEAN column). expressions[0] is the folded node; the
// expressions after it are the pair filters, the plain predicates between two sides that the chain
// held (see pair_filter_sides).
//===----------------------------------------------------------------------===//
#pragma once

#include "ai_dedup.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"

namespace duckdb {

class LogicalAIFactorGraph : public LogicalExtensionOperator {
public:
	LogicalAIFactorGraph(TableIndex result_index, unique_ptr<Expression> node);

	//! Table index of the appended constant-true result column (the region binding it replaces).
	TableIndex result_index;
	//! LIMIT k pushed into the evaluation (AILimitPushdown): stop once k output rows are
	//! CONFIRMED (count products included); unevaluated tuples are simply not emitted. -1 = none.
	int64_t limit = -1;
	//! With a LIMIT that reached the graph through a plain DISTINCT (or a GROUP BY with no aggregate): positions in
	//! the graph's output of the DISTINCT's key columns. The limit then counts distinct key values among the
	//! confirmed tuples, not rows: k copies of one value are one row of the DISTINCT. Empty = count rows.
	vector<idx_t> limit_distinct_cols;
	//! Side consumed EXISTENTIALLY (a MARK join above needs only a boolean per member of this
	//! side): each member completes at its FIRST confirmed tuple, and downstream work flows only
	//! for unsatisfied members. INVALID = none.
	idx_t existential_side = DConstants::INVALID_INDEX;
	//! The consumer does not want the copies of a tuple (a plain DISTINCT, or an aggregate that ignores duplicates
	//! or weighs tuples itself): every distinct surviving tuple is emitted ONCE. The output columns are unchanged.
	bool emit_distinct = false;
	//! With emit_distinct, for an aggregate rewritten onto its weighted form (count, sum, avg): the output carries one
	//! more column after the result column, (result_index, 1), a BIGINT holding the tuple's multiplicity. Only
	//! ever set together with the rewrite that reads the column: a consumer that passes its child's columns on
	//! (a DISTINCT) must not see one more.
	bool emit_weights = false;
	//! The INNER equi-joins the graph absorbed between its sides (the rewrite accepts a chain of cross
	//! products AND inner equi-joins): exact, call-free factors that confine pair domains to equal keys.
	vector<AIExactEdge> exact_edges;
	//! The plain predicates between two sides that the graph absorbed with the filter or join that held them
	//! (`ai_filter(a.x, c.y) AND a.k + c.h > 2`, a join ON p1.id != p2.id): pair_filter_sides[i] = (s, t), s < t,
	//! and expressions[1 + i] the predicate over those two sides' columns. A pair of members the predicate does
	//! not hold for is in no tuple and is never asked; each pair sits beside a semantic factor on the same two
	//! sides in every term (the rewrite sees to it), so it only narrows that factor's pair domain.
	vector<std::pair<idx_t, idx_t>> pair_filter_sides;

public:
	static LogicalAIFactorGraph *TryCast(LogicalOperator &op);
	//! TryCast's test on a const operator.
	static bool Is(const LogicalOperator &op);

	vector<ColumnBinding> GetColumnBindings() override;
	vector<TableIndex> GetTableIndex() const override;
	string GetName() const override;
	string GetExtensionName() const override;
	bool SupportSerialization() const override {
		return false;
	}
	PhysicalOperator &CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) override;
	void ResolveColumnBindings(ColumnBindingResolver &res, vector<ColumnBinding> &bindings) override;

protected:
	void ResolveTypes() override;
};

} // namespace duckdb
