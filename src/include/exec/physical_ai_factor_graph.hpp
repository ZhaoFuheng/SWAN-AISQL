//===----------------------------------------------------------------------===//
// exec/physical_ai_factor_graph.hpp — the n-ary factorized semantic join operator
//
// Every side (child) sinks into its own dictionary of DISTINCT rows + counts (IEJoin-style: k
// sequential build pipelines into one sink, then this operator becomes the source). Evaluation
// is factorized with exact backward pruning:
//   1. unary leaves run over each side's members; a false member is deleted, and with it every
//      tuple that would have contained it (pruning in member currency, not tuple currency);
//   2. edges (binary leaves) run over the SURVIVING pair domains, cheapest domain first; after
//      each edge, deletions cascade to fixed point (a member with no passing partner on an
//      evaluated incident edge dies, shrinking every remaining domain);
//   3. only surviving tuples are enumerated (DFS over the edge graph), expanded by count
//      products. The k-way cross product never exists in row currency.
//===----------------------------------------------------------------------===//
#pragma once

#include "ai_dedup.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/planner/expression.hpp"

#include <unordered_map>

namespace duckdb {
class BoundFunctionExpression;

class PhysicalAIFactorGraph : public PhysicalOperator {
public:
	static constexpr const PhysicalOperatorType TYPE = PhysicalOperatorType::EXTENSION;

	//! A plain predicate between two sides (LogicalAIFactorGraph::pair_filter_sides), s < t. The constructor takes
	//! `predicate` over the concatenated-sides layout and keeps it over the layout [side s's columns, side t's].
	struct PairFilter {
		idx_t s;
		idx_t t;
		unique_ptr<Expression> predicate;
	};

	PhysicalAIFactorGraph(PhysicalPlan &physical_plan, vector<LogicalType> types, unique_ptr<Expression> node,
	                      vector<idx_t> side_widths, vector<AIExactEdge> exact_edges, vector<PairFilter> pair_filters,
	                      int64_t limit, const vector<idx_t> &limit_distinct_cols, idx_t existential_side,
	                      bool emit_distinct, bool emit_weights, idx_t estimated_cardinality);

	//! The folded AI node over the concatenated-sides layout: a conjunction of factors, each a one- or
	//! two-side Boolean tree over its leaves.
	unique_ptr<Expression> node;
	//! Column count per side; prefix sums give each side's offset in the concatenated layout.
	vector<idx_t> side_widths;
	vector<idx_t> side_offsets;
	//! Edges: (side s, side t, the leaf ids of the factors connecting them, their AND as a tree over
	//! positions in `leaf_ids`), s < t. An edge the graph absorbed from an inner equi-join also carries
	//! the join's key columns (`key_s`/`key_t`, positions within each side's row): its pair domain is the
	//! equal-key buckets only. An edge with keys and NO leaves is exact: every bucket pair is true without
	//! a call, so unary deaths cascade across the join exactly as the join would have dropped the rows.
	//! An edge beside a plain predicate on its two sides (`pair_filter`, an index into `pair_filters`) has the
	//! pairs that predicate holds for as its pair domain; it always has leaves and never keys (the rewrite folds
	//! an equality between the same two sides into the predicate).
	struct Edge {
		idx_t s;
		idx_t t;
		vector<idx_t> leaf_ids;
		string tree;
		vector<idx_t> key_s;
		vector<idx_t> key_t;
		idx_t pair_filter = DConstants::INVALID_INDEX;
		bool Keyed() const {
			return !key_s.empty();
		}
		bool Semantic() const {
			return !leaf_ids.empty();
		}
		bool Filtered() const {
			return pair_filter != DConstants::INVALID_INDEX;
		}
	};
	//! One term of the node: a conjunctive factor graph. A node whose tree is a conjunction of factors has
	//! one term; any other shape is its disjunctive normal form, one term per conjunction of literals, and
	//! the result is the union of the terms' results (later terms skip what earlier terms already proved).
	struct TermPlan {
		//! The factors (from AIFactorDecompose in the constructor).
		vector<AIFactor> factors;
		//! Unary leaf ids per side, and the side's Boolean tree over them (the AND of its unary factors,
		//! serialized over positions in `unary_leaves[s]`).
		vector<vector<idx_t>> unary_leaves;
		vector<string> unary_trees;
		//! Per side, the indices (into `factors`) of its unary factors: the side's conjuncts. The sparse scheduler
		//! asks them as separate units, so a conjunct of one side can run before or after a conjunct of another,
		//! as the conjuncts of a per-row filter are ordered, and each conjunct keeps its own pass-rate statistics.
		vector<vector<idx_t>> unary_factors;
		vector<Edge> edges;
	};
	vector<TermPlan> terms;
	//! The absorbed inner equi-joins (see LogicalAIFactorGraph::exact_edges); merged into every term's edges.
	vector<AIExactEdge> exact_edges;
	//! The absorbed plain predicates between two sides (see LogicalAIFactorGraph::pair_filter_sides); each narrows
	//! the semantic edge on its two sides in every term.
	vector<PairFilter> pair_filters;
	//! LIMIT k pushed into the evaluation (-1 = none): the lazy/adaptive scheduler stops
	//! dispatching once k output rows are confirmed.
	int64_t limit;
	//! The limit counts distinct values of these (side, column) keys, not rows (a DISTINCT sits between the LIMIT
	//! and the graph): see LogicalAIFactorGraph::limit_distinct_cols. Empty = rows.
	vector<std::pair<idx_t, idx_t>> limit_keys;
	//! Existentially-consumed side (INVALID = none): see LogicalAIFactorGraph::existential_side.
	idx_t existential_side;
	//! One row per distinct surviving tuple in place of one row per copy, and (emit_weights) its multiplicity in
	//! a last BIGINT column: see LogicalAIFactorGraph::emit_distinct / emit_weights.
	bool emit_distinct;
	bool emit_weights;
	//! Pipeline-source operator -> side id, filled in BuildPipelines: each build pipeline's local
	//! sink state resolves its side from its pipeline's source, independent of scheduling order.
	std::unordered_map<const PhysicalOperator *, idx_t> source_to_side;

public:
	string GetName() const override {
		return "AI_FACTOR_GRAPH";
	}
	InsertionOrderPreservingMap<string> ParamsToString() const override;

	// Sink interface (every child builds its side dictionary; sides finish in child order k-1..0)
	unique_ptr<GlobalSinkState> GetGlobalSinkState(ClientContext &context) const override;
	unique_ptr<LocalSinkState> GetLocalSinkState(ExecutionContext &context) const override;
	SinkResultType Sink(ExecutionContext &context, DataChunk &chunk, OperatorSinkInput &input) const override;
	SinkCombineResultType Combine(ExecutionContext &context, OperatorSinkCombineInput &input) const override;
	SinkFinalizeType Finalize(Pipeline &pipeline, Event &event, ClientContext &context,
	                          OperatorSinkFinalizeInput &input) const override;
	bool IsSink() const override {
		return true;
	}
	bool ParallelSink() const override {
		return false;
	}

	// Source interface (first GetData runs the factorized evaluation, then paginates survivors)
	unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
	SourceResultType GetDataInternal(ExecutionContext &context, DataChunk &chunk,
	                                 OperatorSourceInput &input) const override;
	bool IsSource() const override {
		return true;
	}
	bool ParallelSource() const override {
		return false;
	}

	void BuildPipelines(Pipeline &current, MetaPipeline &meta_pipeline) override;
	vector<const_reference<PhysicalOperator>> GetSources() const override {
		// sink + source over k children: this operator is the source of its own pipeline
		return vector<const_reference<PhysicalOperator>> {*this};
	}
};

} // namespace duckdb
