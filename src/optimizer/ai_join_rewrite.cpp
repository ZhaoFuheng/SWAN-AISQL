#include "optimizer/ai_positional_maps.hpp"
#include "optimizer/ai_join_rewrite.hpp"
#include "optimizer/semi_join_reducer.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/function/function_binder.hpp"
#include "filter_tree_order.hpp"
#include "ai_dedup.hpp"
#include "ai_weighted_aggregates.hpp"
#include "optimizer/ai_filter_tree_build.hpp"
#include "plan/logical_ai_factor_graph.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_order.hpp"

#include "ai_settings.hpp"

#include <functional>
#include <set>
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/projection_index.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "plan/logical_ai_region.hpp"
#include "duckdb/planner/logical_operator_deep_copy.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace duckdb {

namespace {

// Rewrites every reference to `from` into `to`, in operator expressions AND join conditions. Run over the whole
// plan BEFORE the projection's passthrough to `from` is appended, so at replace time the only references to
// `from` are the true consumers above the pushed region (nothing below the projection references it).
class AIRegionBindingReplacer : public LogicalOperatorVisitor {
public:
	AIRegionBindingReplacer(ColumnBinding from, ColumnBinding to) : from(from), to(to) {
	}
	void VisitOperator(LogicalOperator &op) override {
		VisitOperatorChildren(op);
		VisitOperatorExpressions(op);
	}

protected:
	unique_ptr<Expression> VisitReplace(BoundColumnRefExpression &expr, unique_ptr<Expression> *expr_ptr) override {
		if (expr.Binding() == from) {
			expr.BindingMutable() = to;
		}
		return nullptr;
	}

private:
	ColumnBinding from;
	ColumnBinding to;
};

} // namespace

// Collect every column binding the expression tree reads.
static void CollectColumnRefs(const Expression &expr, vector<ColumnBinding> &out) {
	if (expr.GetExpressionType() == ExpressionType::BOUND_COLUMN_REF) {
		out.push_back(expr.Cast<BoundColumnRefExpression>().Binding());
	}
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) { CollectColumnRefs(child, out); });
}

// True iff every binding in `keys` is produced by `side`.
static bool AllContainedIn(const vector<ColumnBinding> &keys, const vector<ColumnBinding> &side) {
	for (auto &k : keys) {
		if (std::find(side.begin(), side.end(), k) == side.end()) {
			return false;
		}
	}
	return true;
}

// Replace every reference to one of `proj`'s output columns with a copy of the projected expression itself, so
// the expression can be evaluated directly against the projection's child. Fails (returns false) if any ref
// points elsewhere -- the caller then leaves the plan untouched.
static bool InlineProjectionRefs(unique_ptr<Expression> &expr, const LogicalProjection &proj) {
	if (expr->GetExpressionType() == ExpressionType::BOUND_COLUMN_REF) {
		auto &binding = expr->Cast<BoundColumnRefExpression>().Binding();
		if (binding.table_index.index != proj.table_index.index) {
			return false;
		}
		const idx_t col = binding.column_index.GetIndex();
		if (col >= proj.expressions.size()) {
			return false;
		}
		expr = proj.expressions[col]->Copy();
		return true;
	}
	bool ok = true;
	ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
		if (ok && !InlineProjectionRefs(child, proj)) {
			ok = false;
		}
	});
	return ok;
}

// The Yannakakis semi-join reducer marks its relational reduction with a SEMI join. Pushing the region below an
// INNER join is call-optimal only when the target side is already reduced to the keys that survive the join --
// otherwise the region would evaluate distinct inputs the join was about to discard (Stage 1 above the join
// never pays for those). The reduction itself is purely relational: it never contains or invokes an AI call.
static bool SubtreeHasSemiReduction(const LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		const auto jt = op.Cast<LogicalComparisonJoin>().join_type;
		if (jt == JoinType::SEMI || jt == JoinType::RIGHT_SEMI) {
			return true;
		}
	}
	for (auto &child : op.children) {
		if (SubtreeHasSemiReduction(*child)) {
			return true;
		}
	}
	return false;
}

// The operator whose child is `target`, or null.
static optional_ptr<LogicalOperator> ParentOf(LogicalOperator &root, LogicalOperator &target) {
	for (auto &child : root.children) {
		if (child.get() == &target) {
			return &root;
		}
		if (auto found = ParentOf(*child, target)) {
			return found;
		}
	}
	return nullptr;
}

//! A FILTER/ORDER_BY above `target` may carry a POSITIONAL projection_map built for `target`'s old output
//! order. The push-below reshapes that order (the region result moves from the end into the pushed side);
//! binding identities are preserved, only their sequence changes, so the map is remapped by identity.
//! The map need not sit on `target`'s direct parent. Every operator without a map of its own passes its child's
//! columns on as one run of its output: a map-less filter or sort, a LIMIT or a DISTINCT as they are, a region,
//! a window or an UNNEST with its own columns after them, a cross product or a join beside its other input's. So
//! the reshape is carried up through those until a map is reached. A region stacked above the pushed one is the
//! ai_reorder=false shape (two unfolded filters over one join, the filter testing both results on top); a window
//! above it is what DuckDB makes of a correlated EXISTS over a one-row table, and the filter over that window
//! then failed with "Failed to bind column reference" because the walk ended at the window. It ends at an
//! operator that names its columns itself (a projection, an aggregate), and at a join's own map, which is
//! remapped by identity when the pass ends: above it the order is the map's and has not changed.
static void RemapParentPositionalMaps(LogicalOperator &root, LogicalOperator &target, vector<ColumnBinding> old_out) {
	optional_ptr<LogicalOperator> cur = &target;
	while (auto parent = ParentOf(root, *cur)) {
		const auto now = cur->GetColumnBindings();
		if (parent->type == LogicalOperatorType::LOGICAL_FILTER ||
		    parent->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
			auto &map = parent->type == LogicalOperatorType::LOGICAL_FILTER
			                ? parent->Cast<LogicalFilter>().projection_map
			                : parent->Cast<LogicalOrder>().projection_map;
			if (!map.empty()) {
				PositionalMapSnapshot::RemapByIdentity(map, old_out, now);
				return; // above here the order is defined by this map, now correct
			}
		} else if (parent->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		           parent->type == LogicalOperatorType::LOGICAL_ANY_JOIN ||
		           parent->type == LogicalOperatorType::LOGICAL_ASOF_JOIN ||
		           parent->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
			auto &join = parent->Cast<LogicalJoin>();
			const bool is_left = join.children[0].get() == cur.get();
			if (!(is_left ? join.left_projection_map : join.right_projection_map).empty()) {
				return;
			}
		}
		// `parent`'s output as it was: its output now, with the run of `cur`'s columns as that run was before
		const auto out = parent->GetColumnBindings();
		idx_t offset = out.size();
		for (idx_t at = 0; !now.empty() && at + now.size() <= out.size(); at++) {
			if (std::equal(now.begin(), now.end(), out.begin() + NumericCast<int64_t>(at))) {
				offset = at;
				break;
			}
		}
		if (offset == out.size()) {
			return; // a projection (or anything else) re-expresses columns by binding: positions stop mattering
		}
		vector<ColumnBinding> parent_old(out.begin(), out.begin() + NumericCast<int64_t>(offset));
		parent_old.insert(parent_old.end(), old_out.begin(), old_out.end());
		parent_old.insert(parent_old.end(), out.begin() + NumericCast<int64_t>(offset + now.size()), out.end());
		old_out = std::move(parent_old);
		cur = parent.get();
	}
}

//! Does `op` return a row whatever its tables hold? An aggregate without GROUP BY does (DuckDB plans a scalar
//! subquery as one, and keeps one constant row of it where its value is not read), a SELECT without a table and a
//! VALUES list do, and so does a projection or a region over such an input.
static bool AlwaysReturnsARow(const LogicalOperator &op) {
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return op.Cast<LogicalAggregate>().groups.empty();
	case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
		return true;
	case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
		return !op.Cast<LogicalExpressionGet>().expressions.empty();
	default:
		break;
	}
	if ((op.type == LogicalOperatorType::LOGICAL_PROJECTION || LogicalAIRegion::Is(op)) && op.children.size() == 1) {
		return AlwaysReturnsARow(*op.children[0]);
	}
	return false;
}

//! A region or a factor graph anywhere in the subtree: operators of ours that no copy can hold.
static bool SubtreeHasAIOperator(const LogicalOperator &op) {
	if (LogicalAIRegion::Is(op) || LogicalAIFactorGraph::Is(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeHasAIOperator(*child)) {
			return true;
		}
	}
	return false;
}

bool AIJoinRewrite::SideIsGated(const LogicalOperator &side) const {
	const LogicalOperator *cur = &side;
	while (LogicalAIRegion::Is(*cur) && cur->children.size() == 1) {
		cur = cur->children[0].get(); // the regions pushed onto this side before, each above the gate of the first
	}
	return row_gates.count(cur) > 0;
}

unique_ptr<LogicalOperator> AIJoinRewrite::BuildRowProbe(unique_ptr<LogicalOperator> &other) {
	// What the copy is taken of: a part of `other` that has a row whenever `other` has one. A region and a
	// projection keep every row of their input, a filter only removes some, and a cross product or an inner join
	// has no row unless each of its inputs has one, so the walk steps down past the operators of ours (a region
	// cannot be copied) to a subtree that holds none. A gate of ours stands for the input it guards.
	reference<unique_ptr<LogicalOperator>> src = other;
	for (;;) {
		auto &node = *src.get();
		if (row_gates.count(&node)) {
			src = node.children[0]->children[0];
		} else if (!SubtreeHasAIOperator(node)) {
			break;
		} else if ((LogicalAIRegion::Is(node) || node.type == LogicalOperatorType::LOGICAL_PROJECTION ||
		            node.type == LogicalOperatorType::LOGICAL_FILTER) &&
		           node.children.size() == 1) {
			src = node.children[0];
		} else if ((node.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
		            (node.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		             node.Cast<LogicalComparisonJoin>().join_type == JoinType::INNER)) &&
		           node.children.size() == 2) {
			src = node.children[SubtreeHasAIOperator(*node.children[0]) ? 1 : 0];
		} else {
			return nullptr;
		}
	}
	// The copy runs beside the original, so it must find a row wherever the original has one: a draw (random(), a
	// sample, the rows a LIMIT keeps) would pick other rows, a scan that is not known to repeat (a pipe, a stream
	// handed in by a client) would leave the original without its rows, and with its AI predicates taken out the
	// copy must not reach an expression that can fail on the rows they reject. The same conditions as the
	// semi-join reducer's copies.
	if (AIPlanDrawsItsRows(optimizer.context, *src.get()) || AIPlanThrowsAboveAIPredicate(*src.get())) {
		return nullptr;
	}
	LogicalOperatorDeepCopy deep_copy(optimizer.binder, nullptr);
	unique_ptr<LogicalOperator> copy;
	try {
		copy = deep_copy.DeepCopy(src.get());
	} catch (...) {
		return nullptr; // a subplan that cannot be serialized
	}
	// No model call is made to find the row: without its AI predicates the copy holds the original's rows and
	// more. (With them it would be the exact input, but a call that fails in the copy and succeeds in the original
	// would close the gate on rows the query returns; a copy that holds more can only leave it open.)
	if (!AIStripAIPredicates(copy)) {
		return nullptr;
	}
	copy->ResolveOperatorTypes();
	// SELECT true FROM <copy> LIMIT 1
	vector<unique_ptr<Expression>> select_list;
	select_list.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)));
	auto projection = make_uniq<LogicalProjection>(optimizer.binder.GenerateTableIndex(), std::move(select_list));
	projection->SetEstimatedCardinality(copy->EstimateCardinality(optimizer.context));
	projection->children.push_back(std::move(copy));
	projection->ResolveOperatorTypes();
	auto limit = make_uniq<LogicalLimit>(BoundLimitNode::ConstantValue(1), BoundLimitNode());
	limit->SetEstimatedCardinality(1);
	limit->children.push_back(std::move(projection));
	limit->ResolveOperatorTypes();
	return std::move(limit);
}

unique_ptr<LogicalOperator> AIJoinRewrite::GateByRowProbe(unique_ptr<LogicalOperator> input,
                                                          unique_ptr<LogicalOperator> probe) {
	// Filter[probe's column; the input's columns](input x probe): every row of the input where the probe found a
	// row, none where it found none, under the input's own column bindings and in their order.
	const idx_t column_count = input->GetColumnBindings().size();
	const auto probe_column = probe->GetColumnBindings()[0];
	const bool has_cardinality = input->has_estimated_cardinality;
	const idx_t cardinality = input->estimated_cardinality;
	auto cross = make_uniq<LogicalCrossProduct>(std::move(input), std::move(probe));
	cross->ResolveOperatorTypes();
	auto gate = make_uniq<LogicalFilter>();
	gate->expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, probe_column));
	for (idx_t i = 0; i < column_count; i++) {
		gate->projection_map.push_back(ProjectionIndex(i));
	}
	if (has_cardinality) {
		cross->SetEstimatedCardinality(cardinality);
		gate->SetEstimatedCardinality(cardinality);
	}
	gate->children.push_back(std::move(cross));
	gate->ResolveOperatorTypes();
	row_gates.insert(gate.get());
	return std::move(gate);
}

void AIJoinRewrite::TryPushBelowJoin(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root) {
	if (!LogicalAIRegion::TryCast(*op) || op->children.size() != 1) {
		return;
	}
	auto &region = *LogicalAIRegion::TryCast(*op);
	const auto pre_push_out = op->GetColumnBindings(); // parents' positional maps index THIS order
	// A region carrying a pushed LIMIT k early-stops on the fan-out counts of its INPUT rows; below the join it
	// no longer sees the fan-out, so the count-weighted stop would be wrong. Keep it above the join (Stage 1).
	if (region.limit >= 0) {
		return;
	}
	// The join is either the region's direct child, or reached through ONE projection (AIRegionRewrite hoists
	// the region above the Filter/Projection child chain; a decompress/arg-building projection commonly sits
	// between the region and the join).
	optional_ptr<LogicalProjection> proj;
	LogicalOperator *join_ptr = region.children[0].get();
	if (join_ptr->type == LogicalOperatorType::LOGICAL_PROJECTION && join_ptr->children.size() == 1) {
		proj = &join_ptr->Cast<LogicalProjection>();
		join_ptr = join_ptr->children[0].get();
	}
	const bool is_inner = join_ptr->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
	                      join_ptr->Cast<LogicalComparisonJoin>().join_type == JoinType::INNER;
	const bool is_cross = join_ptr->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT;
	if ((!is_inner && !is_cross) || join_ptr->children.size() != 2) {
		return;
	}
	// The AI call rewritten to read the join's output directly: through a projection, inline the projected
	// expressions into the call; else use it as-is.
	auto inlined = region.expressions[0]->Copy();
	if (proj && !InlineProjectionRefs(inlined, *proj)) {
		return;
	}
	// The projection may have handed the call a DRAW (SELECT q.v, ai_complete(.. || q.v) over q's nextval()):
	// inlined below the join it would draw again, and the prompt's value would not be the displayed one.
	if (AIExpressionHasVolatileNonAI(*inlined)) {
		return;
	}
	// All columns the call reads must come from exactly ONE join side; that side is where the region goes.
	vector<ColumnBinding> keys;
	CollectColumnRefs(*inlined, keys);
	if (keys.empty()) {
		return; // constant-arg AI call: nothing to key a side on
	}
	const auto left_bindings = join_ptr->children[0]->GetColumnBindings();
	const auto right_bindings = join_ptr->children[1]->GetColumnBindings();
	idx_t side;
	if (AllContainedIn(keys, left_bindings)) {
		side = 0;
	} else if (AllContainedIn(keys, right_bindings)) {
		side = 1;
	} else {
		return; // multi-side key: the AI call spans both inputs -> keep the Stage-1 region above the join
	}
	// Call-optimality gate: below an INNER join, only push onto a side the (purely relational) Yannakakis
	// semi-join reduction has already restricted to surviving keys.
	if (is_inner && !SubtreeHasSemiReduction(*join_ptr->children[side])) {
		return;
	}
	// Below a cross product every row of the side reaches the output where the other input has a row, and none
	// does where it has none: the pushed region would then ask the model about rows the plan as written never
	// shows it (SELECT ai_complete(a.x) FROM a, c with no row in c: one call per row of a, for an empty result).
	// So the side is reduced as a side of an inner join is, by the only thing a join without a key can reduce by:
	// its rows pass a gate that a one-row probe of the other input opens. An input that always returns a row (a
	// scalar subquery) needs no probe, a side that has its gate needs no second one, and where no copy can stand
	// for the other input the region stays above the join. (An inner join's side is reduced by the tables its
	// keys name. Where the other input is empty for a reason those tables do not carry -- a cross product with an
	// empty table inside it -- the side is still asked: a probe there would copy the reducer's own chains into
	// most plans that push a region, for a case that needs an empty input several joins away.)
	unique_ptr<LogicalOperator> probe;
	if (is_cross && !AlwaysReturnsARow(*join_ptr->children[1 - side]) && !SideIsGated(*join_ptr->children[side])) {
		probe = BuildRowProbe(join_ptr->children[1 - side]);
		if (!probe) {
			return;
		}
	}
	const idx_t side_binding_count = side == 0 ? left_bindings.size() : right_bindings.size();
	const auto result_type = region.expressions[0]->GetReturnType();
	const auto dedup_index = region.region_index;

	// --- rebuild ---
	// Region[P?[Join(..)]]  ->  P'?[Join(.., Region[side])]. The region's output binding (dedup_index, 0) flows
	// up through the join (its bindings are the union of its children's); with a projection on top it is
	// re-exposed via an appended passthrough, and consumers are rebound to the projection's new column.
	auto region_node = std::move(op);      // owns Region (child: P or Join)
	unique_ptr<LogicalOperator> proj_node; // owns P if present
	unique_ptr<LogicalOperator> join_node; // owns the Join
	if (proj) {
		proj_node = std::move(region_node->children[0]);
		join_node = std::move(proj_node->children[0]);
	} else {
		join_node = std::move(region_node->children[0]);
	}
	LogicalAIRegion::TryCast(*region_node)->expressions[0] = std::move(inlined);
	region_node->children[0] = std::move(join_node->children[side]);
	if (probe) {
		region_node->children[0] = GateByRowProbe(std::move(region_node->children[0]), std::move(probe));
	}
	join_node->children[side] = std::move(region_node);
	// A non-empty join projection map filters which side columns the join outputs -- the region's appended
	// result column (last position of the side child) must be added or it would be silently dropped.
	if (is_inner) {
		auto &cj = join_node->Cast<LogicalComparisonJoin>();
		auto &map = side == 0 ? cj.left_projection_map : cj.right_projection_map;
		if (!map.empty()) {
			map.push_back(ProjectionIndex(side_binding_count));
		}
	}
	if (proj) {
		auto &proj_ref = proj_node->Cast<LogicalProjection>();
		const idx_t new_col = proj_ref.expressions.size();
		proj_node->children[0] = std::move(join_node);
		op = std::move(proj_node);
		// Rebind consumers of the region result to the projection's about-to-be-appended output. Runs BEFORE
		// the passthrough exists, so the only matches are the true consumers above this projection.
		AIRegionBindingReplacer replacer(ColumnBinding(dedup_index, ProjectionIndex(0)),
		                                 ColumnBinding(proj_ref.table_index, ProjectionIndex(new_col)));
		replacer.VisitOperator(*root);
		op->expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(result_type, ColumnBinding(dedup_index, ProjectionIndex(0))));
	} else {
		op = std::move(join_node);
	}
	op->ResolveOperatorTypes();
	RemapParentPositionalMaps(*root, *op, pre_push_out);
}

void AIJoinRewrite::Rewrite(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root) {
	// The graph is tried at the filter BEFORE its subtree is rewritten: a region whose node reads two sides of a
	// join chain would otherwise be pushed below the chain's top join first (its columns all come from that join's
	// one side), landing above the fan-out of the inner join -- the shape the graph exists to avoid. A node reading
	// one side is not the graph's case and falls through to the push-below as before.
	if (factor_mode && TryFactorGraph(op, root)) {
		for (auto &child : op->children) {
			Rewrite(child, root); // the graph's sides may hold shapes of their own
		}
		return;
	}
	for (auto &child : op->children) {
		Rewrite(child, root);
	}
	TryMarkExistential(*op);
	TryMarkExistentialForConsumer(*op); // the graphs below `op` exist by now
	TryWeighConsumer(*op);
	TryWeighCTEReaders(*op);
	TryPushBelowJoin(op, root);
}

//! Remove speculative pre-filters from a factor-graph side: the graph's unary pre-pass prunes the
//! side EXACTLY, so an estimate-gated leaf node below it is redundant machinery (its calls would
//! dedup, but its embeds and MLP work would not). Result-preserving by the speculative contract.
static void StripSpeculativeBelow(unique_ptr<LogicalOperator> &op) {
	for (auto &child : op->children) {
		StripSpeculativeBelow(child);
	}
	if (op->type != LogicalOperatorType::LOGICAL_FILTER) {
		return;
	}
	auto &filter = op->Cast<LogicalFilter>();
	for (idx_t i = filter.expressions.size(); i-- > 0;) {
		auto &expr = *filter.expressions[i];
		if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
		    expr.Cast<BoundFunctionExpression>().Function().GetName().StartsWith("speculative_ai_")) {
			filter.expressions.erase(filter.expressions.begin() + NumericCast<int64_t>(i));
		}
	}
	if (filter.expressions.empty() && filter.projection_map.empty() && op->children.size() == 1) {
		op = std::move(op->children[0]);
	}
}

//! A MARK join needs only a boolean per RHS key value. When its RHS is (projections over) a
//! factor graph and the mark keys resolve to ONE graph side, tag that side EXISTENTIAL: the
//! scheduler completes each member at its first confirmed tuple and downstream work flows only
//! for unsatisfied members. Sound for mark semantics: >=1 emitted tuple per existing member,
//! none per non-existing.
void AIJoinRewrite::TryMarkExistential(LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		return;
	}
	auto &join = op.Cast<LogicalComparisonJoin>();
	if (join.join_type != JoinType::MARK || join.children.size() != 2) {
		return;
	}
	vector<ColumnBinding> targets;
	for (auto &cond : join.conditions) {
		if (!cond.IsComparison() || cond.GetRHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
			return;
		}
		targets.push_back(cond.GetRHS().Cast<BoundColumnRefExpression>().Binding());
	}
	if (targets.empty()) {
		return;
	}
	reference<LogicalOperator> cur = *join.children[1];
	while (cur.get().type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get().children.size() == 1) {
		auto &proj = cur.get().Cast<LogicalProjection>();
		for (auto &b : targets) {
			if (b.table_index != proj.table_index) {
				return; // key does not come through this projection
			}
			auto &expr = proj.expressions[b.column_index.GetIndex()];
			if (expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
				return;
			}
			b = expr->Cast<BoundColumnRefExpression>().Binding();
		}
		cur = *cur.get().children[0];
	}
	auto *graph = LogicalAIFactorGraph::TryCast(cur.get());
	if (!graph || graph->existential_side != DConstants::INVALID_INDEX) {
		return;
	}
	for (idx_t s = 0; s < graph->children.size(); s++) {
		auto side_bindings = graph->children[s]->GetColumnBindings();
		bool all = true;
		for (auto &b : targets) {
			all = all && std::find(side_bindings.begin(), side_bindings.end(), b) != side_bindings.end();
		}
		if (all) {
			graph->existential_side = s;
			return;
		}
	}
}

//! A join condition the graph takes as part of an exact edge: an equality between a column of one input and a
//! column of the other (DuckDB's planner computes any key expression in a projection below the join, so after
//! column pruning the conditions are column references).
static bool IsKeyEquality(const JoinCondition &cond) {
	// IS NOT DISTINCT FROM would match two NULL keys, which no bucket does: only plain equality. The bucket
	// equality compares values of one type (the binder casts in a projection below).
	return cond.IsComparison() && cond.GetComparisonType() == ExpressionType::COMPARE_EQUAL &&
	       cond.GetLHS().GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
	       cond.GetRHS().GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
	       cond.GetLHS().GetReturnType() == cond.GetRHS().GetReturnType();
}

//! Is `op` an INNER join the factor graph can absorb as exact edges: every condition a key equality?
static bool IsAbsorbableEquiJoin(const LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN || op.children.size() != 2) {
		return false;
	}
	auto &join = op.Cast<LogicalComparisonJoin>();
	if (join.join_type != JoinType::INNER || join.conditions.empty()) {
		return false;
	}
	for (auto &cond : join.conditions) {
		if (!IsKeyEquality(cond)) {
			return false;
		}
	}
	return true;
}

//! Any function of ours in the expression, the speculative copies included.
static bool ExprHasAnyAIFunction(const Expression &expr) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		const auto &name = expr.Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName();
		if (StringUtil::StartsWith(name, "ai_") || StringUtil::StartsWith(name, "speculative_ai_")) {
			return true;
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && ExprHasAnyAIFunction(child)) {
			found = true;
		}
	});
	return found;
}

//! An expression the graph can evaluate by itself for a pair of members, before any verdict: it calls nothing of
//! ours and draws nothing, and it cannot throw. The graph shows it every pair of members of its two sides, and the
//! plan it replaces may have kept some of them from it (the rows of a side that an AI predicate below the join
//! removed), so a predicate that can fail on a value keeps the plan as it is.
static bool IsPlainAndSafe(const Expression &expr) {
	return !expr.IsVolatile() && !ExprHasAnyAIFunction(expr) && !AIExpressionCanThrowNonAI(expr);
}

//! An INNER join the graph can absorb together with conditions that are no key equalities (a.k < c.h, a join
//! predicate such as a.k + c.h > 2): those become pair filters, the plain predicates the graph decides itself for
//! each pair of members.
static bool IsAbsorbablePairJoin(const LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN || op.children.size() != 2) {
		return false;
	}
	auto &join = op.Cast<LogicalComparisonJoin>();
	if (join.join_type != JoinType::INNER || join.conditions.empty()) {
		return false;
	}
	for (auto &cond : join.conditions) {
		const bool plain = cond.IsComparison() ? IsPlainAndSafe(cond.GetLHS()) && IsPlainAndSafe(cond.GetRHS())
		                                       : IsPlainAndSafe(cond.GetJoinExpression());
		if (!plain) {
			return false;
		}
	}
	return true;
}

//! A filter that holds plain predicates only. Over a join chain they are pair filters of the graph (the filter
//! AIRegionRewrite splits off below a region: `ai_filter(a.x, c.y) AND a.k + c.h > 2`).
static bool IsAbsorbablePairFilter(const LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_FILTER || op.children.size() != 1 || op.expressions.empty()) {
		return false;
	}
	for (auto &expr : op.expressions) {
		if (!IsPlainAndSafe(*expr)) {
			return false;
		}
	}
	return true;
}

//! Does any operator of the subtree evaluate a non-AI expression that can throw (a CAST of text to a number)
//! or draw (nextval, random)? The graph sinks every side in full, while a native inner join whose build side came
//! up empty finishes its probe side after one chunk: absorbing such a join would let a throwing expression see
//! rows it never saw, or a draw happen more often. The same barrier the pull-up keeps (Commutes).
static bool SubtreeThrowsOrDraws(const LogicalOperator &op) {
	if (AIOperatorCanThrowNonAI(op) || AIOperatorHasVolatileNonAI(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeThrowsOrDraws(*child)) {
			return true;
		}
	}
	return false;
}

//! Is the filter `op` read, through operators that decide each row from its own values, by something a factor
//! graph serves better than a region does: an aggregate or a DISTINCT (an existential side, one row per distinct
//! tuple, multiplicities), a MARK join it is the right side of (EXISTS / IN), or a materialized CTE it defines
//! (several aggregates over one join)? The graph is tried for a plain predicate between two sides only then. Where
//! the rows are the query's own result the region over the join stays: it asks the same pairs and hands rows on
//! as they are decided, while the graph answers only once every pair is.
static bool GraphConsumerAbove(LogicalOperator &root, LogicalOperator &op) {
	optional_ptr<LogicalOperator> cur = &op;
	while (auto parent = ParentOf(root, *cur)) {
		switch (parent->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_FILTER:
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		case LogicalOperatorType::LOGICAL_DISTINCT:
			return true;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			return parent->Cast<LogicalComparisonJoin>().join_type == JoinType::MARK && parent->children.size() == 2 &&
			       parent->children[1].get() == cur.get();
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return parent->children[0].get() == cur.get();
		default:
			if (!LogicalAIRegion::TryCast(*parent)) {
				return false;
			}
			break;
		}
		cur = parent.get();
	}
	return false;
}

bool AIJoinRewrite::TryFactorGraph(unique_ptr<LogicalOperator> &op, unique_ptr<LogicalOperator> &root) {
	// Match: Filter(sole predicate == #region output) over AIRegion(folded conjunctive node) over a
	// chain of cross products and INNER equi-joins. The folded node's leaves must each read one side
	// (unary) or two sides (edge), with at least one edge -- a semantic pair leaf or an absorbed join --
	// then the region collapses into an n-ary factor graph (member/pair domains with exact backward
	// pruning; neither the cross product nor the join's fan-out ever materializes).
	// Where a consumer above can use the graph (GraphConsumerAbove), the chain may also hold PLAIN predicates
	// between two sides: a filter of them, or an inner join with conditions that are no key equalities. They
	// become pair filters, decided by the graph itself for every pair of members before any call.
	if (op->type != LogicalOperatorType::LOGICAL_FILTER || op->expressions.size() != 1 || op->children.size() != 1) {
		return false;
	}
	auto *region = LogicalAIRegion::TryCast(*op->children[0]);
	if (!region || region->limit >= 0 || region->children.size() != 1) {
		return false;
	}
	const bool sparse_state = AIVarcharSetting(optimizer.context, "ai_factor_state", "sparse") == "sparse";
	// Pair filters exist only as the sparse scheduler's partner domains (as key buckets do).
	const bool pair_filters_wanted = sparse_state && GraphConsumerAbove(*root, *op);
	std::function<bool(const LogicalOperator &, bool)> chain_element = [&](const LogicalOperator &child,
	                                                                       bool with_pair_filters) {
		if (child.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT || IsAbsorbableEquiJoin(child)) {
			return true;
		}
		if (!with_pair_filters) {
			return false;
		}
		// a filter is part of the chain only over more of the chain: over a base input it is that side's own
		return IsAbsorbablePairJoin(child) ||
		       (IsAbsorbablePairFilter(child) && chain_element(*child.children[0], true));
	};
	if (!chain_element(*region->children[0], pair_filters_wanted)) {
		return false;
	}
	auto &pred_ref = *op->expressions[0];
	if (pred_ref.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}
	auto &colref = pred_ref.Cast<BoundColumnRefExpression>();
	if (colref.Binding().table_index != region->region_index || colref.Binding().column_index.GetIndex() != 0) {
		return false;
	}
	if (region->expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
		return false;
	}
	// A sole PLAIN AI predicate (the common 2-way sem_filter(a,b)) is folded into a single-leaf
	// ai_function_with_embed on the fly so the graph -- adaptive streaming, LIMIT/EXISTS, and the
	// prefix-cache declaration -- covers it too. The fold is held locally and only committed when
	// every graph check passes; on any rejection the plan is left untouched for the fallbacks.
	unique_ptr<Expression> folded_local;
	{
		auto &plain_fn = region->expressions[0]->Cast<BoundFunctionExpression>();
		if (plain_fn.Function().GetName() != "ai_function_with_embed") {
			if (!AIIsMixedBoolean(*region->expressions[0])) {
				return false; // speculative wrappers and non-AI predicates never fold
			}
			vector<AIMixedLeaf> leaves;
			auto mixed_tree = AIBuildMixedTree(*region->expressions[0], leaves);
			if (!mixed_tree || leaves.empty()) {
				return false;
			}
			const string tree_str = AIFilterTreeSerialize(*mixed_tree);
			vector<unique_ptr<Expression>> call_prompts, feat_pred, feat_input;
			string meta_str;
			if (!AIBuildMixedLeafArgs(optimizer.context, leaves, call_prompts, feat_pred, feat_input, meta_str)) {
				return false; // a leaf was not bakeable -> leave the plan untouched
			}
			vector<unique_ptr<Expression>> args;
			args.reserve(2 + 3 * leaves.size());
			args.push_back(make_uniq<BoundConstantExpression>(Value(tree_str)));
			for (auto &e : call_prompts) {
				args.push_back(std::move(e));
			}
			for (auto &e : feat_pred) {
				args.push_back(std::move(e));
			}
			for (auto &e : feat_input) {
				args.push_back(std::move(e));
			}
			args.push_back(make_uniq<BoundConstantExpression>(Value(meta_str)));
			auto &catalog = Catalog::GetSystemCatalog(optimizer.context);
			auto &entry = catalog.GetEntry<ScalarFunctionCatalogEntry>(
			    optimizer.context,
			    QualifiedName(catalog.GetName(), Identifier::DefaultSchema(), "ai_function_with_embed"));
			FunctionBinder function_binder(optimizer.context);
			ErrorData error;
			folded_local = function_binder.BindScalarFunction(entry, std::move(args), error);
			if (!folded_local) {
				return false;
			}
		}
	}
	auto &fn = (folded_local ? *folded_local : *region->expressions[0]).Cast<BoundFunctionExpression>();
	// the folded tree must be a pure conjunction of leaves (per-leaf falsity kills its tuples)
	if (fn.GetChildren().empty() || fn.GetChildren()[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
		return false;
	}
	auto &tree_val = fn.GetChildren()[0]->Cast<BoundConstantExpression>().GetValue();
	if (tree_val.IsNull()) {
		return false;
	}
	auto tree = AIFilterTreeParse(StringValue::Get(tree_val));
	if (!tree) {
		return false;
	}
	const idx_t n = tree->LeafCount();
	if (fn.GetChildren().size() < 1 + 3 * n) {
		return false;
	}
	// One try at the graph over the chain: with the plain predicates between its sides as pair filters, or with
	// the operators that hold them left as sides of their own (the shape before pair filters existed). Nothing in
	// the plan is touched until every check has passed, so a failed try leaves the next one, or the fallbacks,
	// the plan as it was.
	auto attempt = [&](const bool with_pair_filters) -> bool {
		// flatten the chain into its base sides; the joins' key equalities become exact edges and every other
		// predicate a pair filter once the sides are known
		struct KeyEquality {
			ColumnBinding left;
			ColumnBinding right;
			LogicalType type;
		};
		vector<unique_ptr<LogicalOperator> *> sides;
		vector<KeyEquality> equalities;                 // (left column, right column) of each key equality
		vector<unique_ptr<Expression>> pair_predicates; // the other conjuncts, copied
		std::function<void(unique_ptr<Expression>)> add_conjuncts = [&](unique_ptr<Expression> expr) {
			if (expr->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
				ExpressionIterator::EnumerateChildren(
				    *expr, [&](unique_ptr<Expression> &child) { add_conjuncts(std::move(child)); });
				return;
			}
			pair_predicates.push_back(std::move(expr));
		};
		std::function<void(unique_ptr<LogicalOperator> &)> flatten = [&](unique_ptr<LogicalOperator> &child) {
			if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
				flatten(child->children[0]);
				flatten(child->children[1]);
			} else if (IsAbsorbableEquiJoin(*child) || (with_pair_filters && IsAbsorbablePairJoin(*child))) {
				for (auto &cond : child->Cast<LogicalComparisonJoin>().conditions) {
					if (IsKeyEquality(cond)) {
						equalities.push_back(KeyEquality {cond.GetLHS().Cast<BoundColumnRefExpression>().Binding(),
						                                  cond.GetRHS().Cast<BoundColumnRefExpression>().Binding(),
						                                  cond.GetLHS().GetReturnType()});
					} else {
						add_conjuncts(JoinCondition::CreateExpression(cond.Copy()));
					}
				}
				flatten(child->children[0]);
				flatten(child->children[1]);
			} else if (with_pair_filters && IsAbsorbablePairFilter(*child) &&
			           chain_element(*child->children[0], true)) {
				for (auto &expr : child->expressions) {
					add_conjuncts(expr->Copy());
				}
				flatten(child->children[0]);
			} else {
				sides.push_back(&child);
			}
		};
		flatten(region->children[0]);
		if (sides.size() < 2) {
			return false;
		}
		vector<vector<ColumnBinding>> side_bindings;
		side_bindings.reserve(sides.size());
		for (auto *side : sides) {
			side_bindings.push_back((*side)->GetColumnBindings());
		}
		auto side_of_binding = [&](const ColumnBinding &b) -> idx_t {
			for (idx_t s = 0; s < side_bindings.size(); s++) {
				if (std::find(side_bindings[s].begin(), side_bindings[s].end(), b) != side_bindings[s].end()) {
					return s;
				}
			}
			return side_bindings.size();
		};
		bool ok = true;
		bool any_edge = false;
		std::function<void(const Expression &, vector<idx_t> &)> collect_sides = [&](const Expression &e,
		                                                                             vector<idx_t> &leaf_sides) {
			if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
				const idx_t s = side_of_binding(e.Cast<BoundColumnRefExpression>().Binding());
				if (s >= side_bindings.size()) {
					ok = false; // references something outside the cross -> not our shape
				} else if (std::find(leaf_sides.begin(), leaf_sides.end(), s) == leaf_sides.end()) {
					leaf_sides.push_back(s);
				}
				return;
			}
			ExpressionIterator::EnumerateChildren(e,
			                                      [&](const Expression &child) { collect_sides(child, leaf_sides); });
		};
		// Pair filters: one per pair of sides a plain predicate reads, the AND of the predicates on that pair. A
		// predicate that reads ONE side is that side's own filter and goes below the graph (DuckDB leaves one above
		// the join when it has rewritten a.k + c.h > 2 to a.k + a.g > 2 on the strength of a.g = c.h); one that
		// reads three sides, or none, is neither, and this try ends.
		struct PairFilter {
			idx_t s;
			idx_t t;
			unique_ptr<Expression> predicate;
		};
		vector<PairFilter> pair_filters;
		vector<vector<unique_ptr<Expression>>> side_predicates(sides.size());
		auto pair_filter_of = [&](idx_t a, idx_t b) {
			return std::find_if(pair_filters.begin(), pair_filters.end(),
			                    [&](const PairFilter &f) { return f.s == MinValue(a, b) && f.t == MaxValue(a, b); });
		};
		for (auto &predicate : pair_predicates) {
			vector<idx_t> read;
			collect_sides(*predicate, read);
			if (!ok || read.empty() || read.size() > 2 || predicate->GetReturnType().id() != LogicalTypeId::BOOLEAN) {
				return false;
			}
			if (read.size() == 1) {
				side_predicates[read[0]].push_back(std::move(predicate));
				continue;
			}
			auto it = pair_filter_of(read[0], read[1]);
			if (it == pair_filters.end()) {
				pair_filters.push_back(
				    PairFilter {MinValue(read[0], read[1]), MaxValue(read[0], read[1]), std::move(predicate)});
			} else {
				it->predicate = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
				                                                      std::move(it->predicate), std::move(predicate));
			}
		}
		// Exact edges: one per pair of sides an equality connects, its conditions' columns as key positions within
		// each side's row (several conditions between the same two sides form one composite key). An equality
		// between two sides that have a pair filter joins that filter instead: the edge's pair domain is then one
		// bit matrix, not buckets cut down by a predicate.
		vector<AIExactEdge> exact_edges;
		for (auto &eq : equalities) {
			idx_t a = side_of_binding(eq.left), b = side_of_binding(eq.right);
			if (a >= sides.size() || b >= sides.size() || a == b) {
				return false; // a key the chain does not own, or both keys on one side: not our shape
			}
			auto filter = pair_filter_of(a, b);
			if (filter != pair_filters.end()) {
				filter->predicate = make_uniq<BoundConjunctionExpression>(
				    ExpressionType::CONJUNCTION_AND, std::move(filter->predicate),
				    BoundComparisonExpression::Create(ExpressionType::COMPARE_EQUAL,
				                                      make_uniq<BoundColumnRefExpression>(eq.type, eq.left),
				                                      make_uniq<BoundColumnRefExpression>(eq.type, eq.right)));
				continue;
			}
			ColumnBinding ka = eq.left, kb = eq.right;
			if (a > b) {
				std::swap(a, b);
				std::swap(ka, kb);
			}
			const idx_t pos_a = NumericCast<idx_t>(std::find(side_bindings[a].begin(), side_bindings[a].end(), ka) -
			                                       side_bindings[a].begin());
			const idx_t pos_b = NumericCast<idx_t>(std::find(side_bindings[b].begin(), side_bindings[b].end(), kb) -
			                                       side_bindings[b].begin());
			auto it = std::find_if(exact_edges.begin(), exact_edges.end(),
			                       [&](const AIExactEdge &e) { return e.s == a && e.t == b; });
			if (it == exact_edges.end()) {
				exact_edges.push_back(AIExactEdge {a, b, {}, {}});
				it = exact_edges.end() - 1;
			}
			it->s_cols.push_back(pos_a);
			it->t_cols.push_back(pos_b);
		}
		// A keyed graph confines every pair domain to equal-key buckets, which only the sparse scheduler walks (the
		// dense scheduler and the staged fallback enumerate whole pair domains). Pair filters likewise.
		bool side_filtered = false;
		for (auto &predicates : side_predicates) {
			side_filtered = side_filtered || !predicates.empty();
		}
		const bool confined = !exact_edges.empty() || !pair_filters.empty() || side_filtered;
		if (confined && !sparse_state) {
			return false;
		}
		// An absorbed join evaluates both inputs in full; a side that can throw or draw keeps the native join, whose
		// empty build side would have cut the other side short.
		if (confined) {
			for (auto *side : sides) {
				if (SubtreeThrowsOrDraws(**side)) {
					return false;
				}
			}
		}
		// Pair-domain guard. The sparse scheduler's state follows the calls made, not the domain, so it takes any
		// forest of edges whatever the sides' sizes. The dense scheduler keeps one byte per (left, right) pair of
		// each edge, and a cyclic edge graph takes the staged schedule, which materialises each edge's live pair
		// list: for those, above ai_factor_pair_limit estimated pairs (the sides' cardinalities, an upper bound on
		// their distinct inputs) the plan is left to the region over the cross product, which streams the pairs.
		// A pair filter keeps two bits per pair of its two sides: the same limit.
		const uint64_t pair_limit = AIUBigintSetting(optimizer.context, "ai_factor_pair_limit", 100000000ULL);
		vector<idx_t> side_card(sides.size(), 0);
		for (idx_t s = 0; s < sides.size(); s++) {
			side_card[s] = (*sides[s])->EstimateCardinality(optimizer.context);
		}
		double largest_domain = 0;
		vector<idx_t> uf(sides.size()); // union-find over sides: a cycle = an edge inside one component
		for (idx_t s = 0; s < sides.size(); s++) {
			uf[s] = s;
		}
		std::function<idx_t(idx_t)> find = [&](idx_t s) {
			return uf[s] == s ? s : (uf[s] = find(uf[s]));
		};
		bool cyclic = false;
		std::set<std::pair<idx_t, idx_t>> seen_edges; // leaves on the same two sides share one edge
		// Each leaf's sides, then the tree's factors: the top-level conjuncts (ANDs flattened), each a leaf or an
		// OR/NOT subtree whose leaves read one side or one pair of sides. A factor spanning three sides, or an
		// OR/NOT at the top that spans three sides, is not a factor and the join stays a region.
		vector<vector<idx_t>> all_leaf_sides(n);
		std::set<idx_t> sides_read; // the sides any leaf reads
		for (idx_t l = 0; l < n && ok; l++) {
			for (idx_t part = 0; part < 3; part++) {
				collect_sides(*fn.GetChildren()[1 + part * n + l], all_leaf_sides[l]);
			}
			std::sort(all_leaf_sides[l].begin(), all_leaf_sides[l].end());
			sides_read.insert(all_leaf_sides[l].begin(), all_leaf_sides[l].end());
		}
		// Over an absorbed join, a node whose leaves all read ONE side is the push-below's case (a streaming region on
		// the reduced side, no sink of both inputs); the graph takes the node only when its leaves span two sides.
		if (!exact_edges.empty() && sides_read.size() < 2) {
			return false;
		}
		// The node's terms: one when the tree is a conjunction of factors, else its disjunctive normal form
		// (capped by ai_factor_max_terms), each term a conjunctive factor graph, results united.
		const idx_t max_terms = NumericCast<idx_t>(AIUBigintSetting(optimizer.context, "ai_factor_max_terms", 16));
		vector<vector<AIFactor>> terms;
		if (!ok || !AIFactorTerms(*tree, all_leaf_sides, max_terms, terms)) {
			return false;
		}
		// A pair filter narrows the pair domain of a semantic factor: every term has to hold one on the filter's two
		// sides (a term without one would need the predicate as an edge of its own, which the graph does not have),
		// and the pair domain has to fit the filter's bit matrix.
		for (auto &filter : pair_filters) {
			for (auto &factors : terms) {
				const bool beside_a_factor = std::any_of(factors.begin(), factors.end(), [&](const AIFactor &factor) {
					return factor.sides.size() == 2 && factor.sides[0] == filter.s && factor.sides[1] == filter.t;
				});
				if (!beside_a_factor) {
					return false;
				}
			}
			if (static_cast<double>(side_card[filter.s]) * static_cast<double>(side_card[filter.t]) >
			    static_cast<double>(pair_limit)) {
				return false;
			}
		}
		any_edge = terms.size() > 1 || !exact_edges.empty(); // several terms, or a join, are worth the graph even
		                                                     // where every semantic factor is one-sided
		for (auto &factors : terms) {
			for (idx_t s = 0; s < sides.size(); s++) {
				uf[s] = s; // the cycle check is per term
			}
			seen_edges.clear();
			// the absorbed joins connect their sides in every term; a semantic edge between the same two sides merges
			// into that edge (one edge, keyed and semantic) rather than closing a cycle
			for (auto &exact : exact_edges) {
				seen_edges.insert(std::make_pair(exact.s, exact.t));
				const idx_t a = find(exact.s), b = find(exact.t);
				if (a == b) {
					cyclic = true;
				} else {
					uf[a] = b;
				}
			}
			for (auto &factor : factors) {
				if (factor.sides.size() != 2) {
					continue;
				}
				const double pairs =
				    static_cast<double>(side_card[factor.sides[0]]) * static_cast<double>(side_card[factor.sides[1]]);
				largest_domain = MaxValue<double>(largest_domain, pairs);
				const auto key = std::make_pair(factor.sides[0], factor.sides[1]);
				if (seen_edges.insert(key).second) {
					const idx_t a = find(factor.sides[0]), b = find(factor.sides[1]);
					if (a == b) {
						cyclic = true; // an edge between two already-connected sides closes a cycle
					} else {
						uf[a] = b;
					}
				}
				any_edge = true;
			}
		}
		if ((!sparse_state || cyclic) && largest_domain > static_cast<double>(pair_limit)) {
			ok = false; // too large a pair domain for per-pair state
		}
		if (cyclic && confined) {
			ok = false; // the staged (cyclic) schedule walks whole pair domains: it has no keyed or filtered form
		}
		if (!ok || !any_edge) {
			return false;
		}
		// The filter's output as its parents index it: an absorbed join may have projected side columns away, and
		// the graph exposes every side column, so the positional maps above are remapped by binding identity (the
		// consumers' column references re-resolve against the wider output on their own).
		const auto filter_out = op->GetColumnBindings();
		auto graph = make_uniq<LogicalAIFactorGraph>(
		    region->region_index, folded_local ? std::move(folded_local) : std::move(region->expressions[0]));
		graph->exact_edges = std::move(exact_edges);
		for (auto &filter : pair_filters) {
			graph->pair_filter_sides.emplace_back(filter.s, filter.t);
			graph->expressions.push_back(std::move(filter.predicate));
		}
		for (idx_t s = 0; s < sides.size(); s++) {
			StripSpeculativeBelow(*sides[s]);
			if (!side_predicates[s].empty()) {
				// the side's own plain predicates: a filter over it, so the rows they drop never become members
				auto side_filter = make_uniq<LogicalFilter>();
				side_filter->expressions = std::move(side_predicates[s]);
				side_filter->children.push_back(std::move(*sides[s]));
				side_filter->ResolveOperatorTypes();
				graph->children.push_back(std::move(side_filter));
			} else {
				graph->children.push_back(std::move(*sides[s]));
			}
		}
		graph->ResolveOperatorTypes();
		op = std::move(graph);
		RemapParentPositionalMaps(*root, *op, filter_out);
		return true;
	};
	if (pair_filters_wanted && attempt(true)) {
		return true;
	}
	return chain_element(*region->children[0], false) && attempt(false);
}

//===--------------------------------------------------------------------===//
// DISTINCT / duplicate-insensitive aggregate consumers: skip the expand entirely
//===--------------------------------------------------------------------===//

namespace {
// Small binding set (linear -- these sets stay tiny).
struct BindingSet {
	vector<ColumnBinding> v;
	bool Contains(const ColumnBinding &b) const {
		return std::find(v.begin(), v.end(), b) != v.end();
	}
	void Add(const ColumnBinding &b) {
		if (!Contains(b)) {
			v.push_back(b);
		}
	}
	void Remove(const ColumnBinding &b) {
		v.erase(std::remove(v.begin(), v.end(), b), v.end());
	}
	bool Empty() const {
		return v.empty();
	}
};
} // namespace

static void AddColumnRefs(const Expression &e, BindingSet &s) {
	if (e.GetExpressionType() == ExpressionType::BOUND_COLUMN_REF) {
		s.Add(e.Cast<BoundColumnRefExpression>().Binding());
	}
	ExpressionIterator::EnumerateChildren(e, [&](const Expression &c) { AddColumnRefs(c, s); });
}

// Scope check: an AI call anywhere in the expression (e.g. `GROUP BY ai_classify(x)` holds the call in the
// aggregate's group exprs, where no region is ever built -- the SEMI conversion is then the only lever that
// shrinks the call's input from the fan-out to the survivors).
static bool ExprHasAICall(const Expression &e) {
	if (e.GetExpressionType() == ExpressionType::BOUND_FUNCTION) {
		const auto name = e.Cast<BoundFunctionExpression>().Function().GetName();
		if (name == "ai_function_with_embed" || name == "ai_filter" || name == "ai_classify" || name == "ai_score" ||
		    name == "ai_complete") {
			return true;
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(e, [&](const Expression &c) {
		if (!found && ExprHasAICall(c)) {
			found = true;
		}
	});
	return found;
}

static bool OpHasAICall(const LogicalOperator &op) {
	for (auto &e : op.expressions) {
		if (ExprHasAICall(*e)) {
			return true;
		}
	}
	return false;
}

// A consumer whose result depends only on the SET of its input rows (not the multiset): plain DISTINCT, or an
// aggregate whose every function is duplicate-insensitive (DISTINCT-qualified, min/max, bool_and/bool_or).
// Fills `needed` with every column the consumer reads. DISTINCT ON is row-picking (order-sensitive) -> false.
static bool ConsumerIsDuplicateInsensitive(LogicalOperator &op, BindingSet &needed, bool &has_ai) {
	if (op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
		auto &distinct = op.Cast<LogicalDistinct>();
		if (distinct.distinct_type != DistinctType::DISTINCT) {
			return false;
		}
		for (auto &t : distinct.distinct_targets) {
			AddColumnRefs(*t, needed);
			has_ai = has_ai || ExprHasAICall(*t);
		}
		if (needed.Empty()) {
			for (auto &b : op.children[0]->GetColumnBindings()) {
				needed.Add(b);
			}
		}
		return true;
	}
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &agg = op.Cast<LogicalAggregate>();
		if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
			return false;
		}
		for (auto &g : agg.groups) {
			AddColumnRefs(*g, needed);
			has_ai = has_ai || ExprHasAICall(*g);
		}
		for (auto &e : agg.expressions) {
			if (e->GetExpressionType() != ExpressionType::BOUND_AGGREGATE) {
				return false;
			}
			auto &ae = e->Cast<BoundAggregateExpression>();
			if (!AIAggregateIgnoresDuplicates(ae)) {
				return false; // e.g. count(*)/sum, or max(x, n): the fan-out multiplicity IS the answer
			}
			for (auto &c : ae.GetChildren()) {
				AddColumnRefs(*c, needed);
				has_ai = has_ai || ExprHasAICall(*c);
			}
			if (ae.GetFilter()) {
				AddColumnRefs(*ae.GetFilter(), needed);
			}
		}
		return true;
	}
	return false;
}

// A duplicate-insensitive consumer reading only ONE side S of an INNER join below it makes the join's fan-out
// meaningless: the distinct SET of S-side tuples in the join output is exactly `S with >= 1 match` = S SEMI O.
// Convert the join to (RIGHT_)SEMI so the fan-out is never produced ANYWHERE -- each S row flows once, the AI
// region (in the chain) folds the survivors, and the expand/broadcast step disappears with the duplicates.
// Intermediate ops are per-row functions/filters over S columns, so they map the same set either way.
bool AIJoinRewrite::TrySemiConvertForConsumer(LogicalOperator &consumer) {
	BindingSet needed;
	bool saw_ai = false;
	if (consumer.children.size() != 1 || !ConsumerIsDuplicateInsensitive(consumer, needed, saw_ai) || needed.Empty()) {
		return false;
	}
	// Walk down through row-preserving ops, tracking what each level needs from below. Projections are opaque
	// (their outputs replace the visible bindings); regions/filters pass child bindings through. A projection
	// expression nobody above needs is recorded for nullification -- after the SEMI conversion the dropped
	// side's bindings no longer exist, so dead expressions over them (e.g. a decompress of the other side's
	// column) must not dangle; replacing them with a typed NULL keeps output arity and indices stable.
	struct DeadExprs {
		LogicalProjection *proj;
		vector<idx_t> dead;
	};
	vector<DeadExprs> deads;
	bool saw_region = false;
	vector<LogicalOperator *> chain; // the row-preserving ops between the consumer and the join, top-down
	// every slot the consumer keeps an expression in: an aggregate's GROUP BY list (nextval() AS g ... GROUP BY g,
	// sitting directly on the join) as well as its aggregates, a DISTINCT's targets
	if (AIOperatorHasVolatileNonAI(consumer)) {
		return false; // DISTINCT id, nextval(): the join's duplicates are distinct rows, the fan-out is the result
	}
	LogicalOperator *cur = consumer.children[0].get();
	while (cur->children.size() == 1) {
		if (AIOperatorHasVolatileNonAI(*cur)) {
			return false; // a draw on the chain (nextval() AS v, WHERE nextval() > 3): which duplicates it sees is the
			              // result
		}
		if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &proj = cur->Cast<LogicalProjection>();
			BindingSet below;
			DeadExprs de {&proj, {}};
			for (idx_t i = 0; i < proj.expressions.size(); i++) {
				if (needed.Contains(ColumnBinding(proj.table_index, ProjectionIndex(i)))) {
					AddColumnRefs(*proj.expressions[i], below);
				} else {
					de.dead.push_back(i);
				}
			}
			deads.push_back(std::move(de));
			needed = std::move(below);
		} else if (LogicalAIRegion::TryCast(*cur)) {
			auto &region = *LogicalAIRegion::TryCast(*cur);
			needed.Remove(ColumnBinding(region.region_index, ProjectionIndex(0)));
			for (auto &e : region.expressions) {
				AddColumnRefs(*e, needed); // the region evaluates its call regardless of consumers
			}
			saw_region = true;
		} else if (cur->type == LogicalOperatorType::LOGICAL_FILTER) {
			for (auto &e : cur->expressions) {
				AddColumnRefs(*e, needed);
			}
		} else {
			break;
		}
		saw_ai = saw_ai || OpHasAICall(*cur);
		chain.push_back(cur);
		cur = cur->children[0].get();
	}
	if (cur->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN || cur->children.size() != 2) {
		return false;
	}
	auto &join = cur->Cast<LogicalComparisonJoin>();
	if (join.join_type != JoinType::INNER || needed.Empty() || !(saw_region || saw_ai)) {
		return false; // scoped to AI plans (a region or AI call in the consumer/chain); relational stays native
	}
	const auto left_bindings = join.children[0]->GetColumnBindings();
	const auto right_bindings = join.children[1]->GetColumnBindings();
	idx_t side;
	if (AllContainedIn(needed.v, left_bindings)) {
		side = 0;
	} else if (AllContainedIn(needed.v, right_bindings)) {
		side = 1;
	} else {
		return false; // the consumer genuinely reads both sides -> multiplicity may matter downstream shapes
	}
	// A filter on the chain may carry a POSITIONAL projection_map (ColumnLifetimeAnalyzer) over its child's output.
	// The conversion drops the other side's columns from the join's output, and regions and map-less filters
	// pass that change up, so every such map is remapped by binding identity -- bottom-up, because each op's
	// new output depends on the maps below it. (A stale map selected the region's result in place of the kept
	// column: "Failed to bind column reference", SWAN 2.0 DISTINCT-over-join.)
	vector<vector<ColumnBinding>> old_child_out;
	for (auto *op : chain) {
		old_child_out.push_back(op->children[0]->GetColumnBindings());
	}
	// A RIGHT_SEMI join is a hash join's: no join on a condition without an equality (l.w < m.w, a nested-loop join)
	// runs one, and DuckDB never turns a SEMI join on such a condition round for that reason. There the two inputs
	// change places, each condition with them, and the kept side is the left one of a SEMI join. The join's output
	// is the kept side's columns either way; the maps above are remapped by identity below.
	idx_t has_range = 0;
	if (side == 1 && !join.HasEquality(has_range)) {
		std::swap(join.children[0], join.children[1]);
		for (auto &cond : join.conditions) {
			if (cond.IsComparison()) {
				auto left = cond.RightReference()->Copy();
				auto right = cond.LeftReference()->Copy();
				cond = JoinCondition(std::move(left), std::move(right),
				                     FlipComparisonExpression(cond.GetComparisonType()));
			}
		}
		std::swap(join.left_projection_map, join.right_projection_map);
		side = 0;
	}
	join.join_type = side == 0 ? JoinType::SEMI : JoinType::RIGHT_SEMI;
	for (idx_t i = chain.size(); i-- > 0;) {
		if (chain[i]->type == LogicalOperatorType::LOGICAL_FILTER) {
			auto &map = chain[i]->Cast<LogicalFilter>().projection_map;
			if (!map.empty()) {
				PositionalMapSnapshot::RemapByIdentity(map, old_child_out[i],
				                                       chain[i]->children[0]->GetColumnBindings());
			}
		}
	}
	for (auto &de : deads) {
		for (const idx_t i : de.dead) {
			de.proj->expressions[i] =
			    make_uniq<BoundConstantExpression>(Value(de.proj->expressions[i]->GetReturnType()));
		}
	}
	return true;
}

// The same consumer over a SEMANTIC join. A factor graph cannot become a SEMI join (its sides are compared by the
// model, not by a key), but it has the same lever: a side consumed existentially completes each member at its
// first confirmed tuple. A duplicate-insensitive consumer that reads only side S sees the SET of S's rows that
// have a surviving tuple, which is exactly what the existential graph emits (>= 1 tuple per such row, none for
// the others); how many partners each row has, and which, reaches nothing above. So the side is tagged, as
// TryMarkExistential tags it under a MARK join, and `SELECT DISTINCT a.x FROM a, c WHERE ai_filter(a.x, c.y)`
// asks what `... WHERE EXISTS (SELECT 1 FROM c WHERE ai_filter(a.x, c.y))` asks instead of every pair.
//! Follows `needed`, the columns read above `cur`, down a chain of operators that decide each row from its own
//! values (projections, filters, regions), turning it into what is read below each of them: the walk of
//! TrySemiConvertForConsumer. Returns the operator the chain ends at (one with no child, or several), or null
//! where the chain holds another operator or a draw, which sees every duplicate.
static LogicalOperator *FollowNeededDown(LogicalOperator *cur, BindingSet &needed) {
	while (cur->children.size() == 1) {
		if (AIOperatorHasVolatileNonAI(*cur)) {
			return nullptr;
		}
		if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &proj = cur->Cast<LogicalProjection>();
			BindingSet below;
			for (idx_t i = 0; i < proj.expressions.size(); i++) {
				if (needed.Contains(ColumnBinding(proj.table_index, ProjectionIndex(i)))) {
					AddColumnRefs(*proj.expressions[i], below);
				}
			}
			needed = std::move(below);
		} else if (LogicalAIRegion::TryCast(*cur)) {
			auto &region = *LogicalAIRegion::TryCast(*cur);
			needed.Remove(ColumnBinding(region.region_index, ProjectionIndex(0)));
			for (auto &e : region.expressions) {
				AddColumnRefs(*e, needed); // the region evaluates its call whoever reads it
			}
		} else if (cur->type == LogicalOperatorType::LOGICAL_FILTER) {
			for (auto &e : cur->expressions) {
				AddColumnRefs(*e, needed);
			}
		} else {
			return nullptr;
		}
		cur = cur->children[0].get();
	}
	return cur;
}

//! Tags the side of `graph` that holds every column in `needed` existential; false when they come from two
//! sides or more (every surviving pair is then part of what is read), or from none.
static bool MarkExistentialSide(LogicalAIFactorGraph &graph, BindingSet &needed) {
	if (graph.existential_side != DConstants::INVALID_INDEX || graph.limit >= 0) {
		return false;
	}
	needed.Remove(ColumnBinding(graph.result_index, ProjectionIndex(0))); // the graph's constant-true column
	if (needed.Empty()) {
		return false; // nothing read from any side (DISTINCT over a constant): not this rule's case
	}
	for (idx_t s = 0; s < graph.children.size(); s++) {
		if (AllContainedIn(needed.v, graph.children[s]->GetColumnBindings())) {
			graph.existential_side = s;
			return true;
		}
	}
	return false;
}

void AIJoinRewrite::TryMarkExistentialForConsumer(LogicalOperator &consumer) {
	BindingSet needed;
	bool saw_ai = false;
	if (consumer.children.size() != 1 || !ConsumerIsDuplicateInsensitive(consumer, needed, saw_ai) || needed.Empty()) {
		return;
	}
	if (AIOperatorHasVolatileNonAI(consumer)) {
		return; // DISTINCT id, nextval(): each duplicate draws, so the fan-out is the result
	}
	auto *bottom = FollowNeededDown(consumer.children[0].get(), needed);
	auto *graph = bottom ? LogicalAIFactorGraph::TryCast(*bottom) : nullptr;
	if (graph) {
		MarkExistentialSide(*graph, needed);
	}
}

//===--------------------------------------------------------------------===//
// Aggregates over a factor graph: weigh each distinct tuple instead of reading every copy of it
//===--------------------------------------------------------------------===//
// The graph keeps one representative per distinct row of a side and how often it occurs; its source used to hand
// every surviving tuple to its consumer once per copy (the product of its members' counts). An aggregate does not
// need the copies, only how many there are. So for a consumer that can do without them the graph emits each
// distinct tuple ONCE (LogicalAIFactorGraph::emit_distinct). Where an aggregate counts copies (count, sum, avg),
// the multiplicity is added as a column (emit_weights), routed up to it, and the aggregate replaced in place by
// its weighted form (ai_weighted_aggregates.hpp): the same aggregate, state and result type, adding a row `weight`
// times in one step. One aggregate with no such form (list, string_agg, median ...) keeps the expanded rows for
// the whole operator.

namespace {
//! What an aggregate needs from a graph that emits each distinct tuple once.
enum class AIWeightUse : uint8_t {
	NONE,     //! the copies of a row cannot change it (DISTINCT, min, max, any_value ...): nothing to do
	WEIGHTED, //! count, sum, avg: reads the multiplicity
	EXPANDED  //! anything else: it has to see every copy
};
} // namespace

static AIWeightUse ClassifyAggregate(const BoundAggregateExpression &ae) {
	if (AIAggregateIgnoresCopies(ae)) {
		return AIWeightUse::NONE;
	}
	return AICanWeighAggregate(ae) ? AIWeightUse::WEIGHTED : AIWeightUse::EXPANDED;
}

//! Can `consumer` (a plain DISTINCT or an aggregate) do without the copies of its input rows? `uses` gets one
//! entry per aggregate, `weighs` whether one of them counts the copies.
static bool ClassifyConsumer(LogicalOperator &consumer, vector<AIWeightUse> &uses, bool &weighs) {
	if (consumer.children.size() != 1) {
		return false;
	}
	if (consumer.type == LogicalOperatorType::LOGICAL_DISTINCT) {
		if (consumer.Cast<LogicalDistinct>().distinct_type != DistinctType::DISTINCT) {
			return false; // DISTINCT ON picks one row per key
		}
	} else if (consumer.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		for (auto &e : consumer.expressions) {
			if (e->GetExpressionType() != ExpressionType::BOUND_AGGREGATE) {
				return false;
			}
			const auto use = ClassifyAggregate(e->Cast<BoundAggregateExpression>());
			if (use == AIWeightUse::EXPANDED) {
				return false;
			}
			weighs = weighs || use != AIWeightUse::NONE;
			uses.push_back(use);
		}
	} else {
		return false;
	}
	return !AIOperatorHasVolatileNonAI(consumer); // a draw per row: every copy is a row of its own
}

//! The operators between a consumer and what it reads, top down, as long as each decides a row from the row's own
//! values, so that all copies of a tuple fare alike: projections, filters and, where `regions`, regions. Returns
//! the operator the chain ends at; null where it holds anything else (a LIMIT, a join, a window want the rows)
//! or a draw.
static LogicalOperator *RowWiseChain(LogicalOperator *cur, vector<LogicalOperator *> &chain, bool regions = true) {
	while (cur->children.size() == 1) {
		if (AIOperatorHasVolatileNonAI(*cur)) {
			return nullptr;
		}
		if (cur->type != LogicalOperatorType::LOGICAL_PROJECTION && cur->type != LogicalOperatorType::LOGICAL_FILTER &&
		    !(regions && LogicalAIRegion::TryCast(*cur))) {
			return nullptr;
		}
		chain.push_back(cur);
		cur = cur->children[0].get();
	}
	return cur;
}

//! Routes the weight column up `chain` (top down, as RowWiseChain collects it) from the binding it has below the
//! chain's last operator, and returns its binding above the first. A projection gets a passthrough column; a
//! region passes its child's columns on; a filter does too unless it selects columns by POSITION, and the region
//! below it has just moved its own result column one place to the right. `child_out_before` holds, per operator,
//! its child's columns before the weight was added below.
static ColumnBinding RouteWeightUp(const vector<LogicalOperator *> &chain,
                                   const vector<vector<ColumnBinding>> &child_out_before, ColumnBinding weight) {
	for (idx_t i = chain.size(); i-- > 0;) {
		auto &op = *chain[i];
		if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &proj = op.Cast<LogicalProjection>();
			proj.expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, weight));
			weight = ColumnBinding(proj.table_index, ProjectionIndex(proj.expressions.size() - 1));
		} else if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
			auto &map = op.Cast<LogicalFilter>().projection_map;
			if (!map.empty()) {
				const auto child_out = op.children[0]->GetColumnBindings();
				PositionalMapSnapshot::RemapByIdentity(map, child_out_before[i], child_out);
				const auto at = std::find(child_out.begin(), child_out.end(), weight);
				D_ASSERT(at != child_out.end());
				map.emplace_back(NumericCast<idx_t>(at - child_out.begin()));
			}
		}
		op.ResolveOperatorTypes();
	}
	return weight;
}

static vector<vector<ColumnBinding>> ChildColumns(const vector<LogicalOperator *> &chain) {
	vector<vector<ColumnBinding>> out;
	for (auto *op : chain) {
		out.push_back(op->children[0]->GetColumnBindings());
	}
	return out;
}

//! Replaces the aggregates of `consumer` that count copies by their weighted forms over `weight`.
static void WeighAggregates(ClientContext &context, LogicalOperator &consumer, const vector<AIWeightUse> &uses,
                            ColumnBinding weight) {
	for (idx_t i = 0; i < consumer.expressions.size(); i++) {
		if (uses[i] != AIWeightUse::WEIGHTED) {
			continue;
		}
		auto &old = consumer.expressions[i]->Cast<BoundAggregateExpression>();
		consumer.expressions[i] =
		    AIWeighAggregate(context, old, make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, weight));
	}
	consumer.ResolveOperatorTypes();
}

void AIJoinRewrite::TryWeighConsumer(LogicalOperator &consumer) {
	vector<AIWeightUse> uses;
	bool weighs = false;
	if (!ClassifyConsumer(consumer, uses, weighs)) {
		return;
	}
	vector<LogicalOperator *> chain;
	auto *bottom = RowWiseChain(consumer.children[0].get(), chain);
	auto *graph = bottom ? LogicalAIFactorGraph::TryCast(*bottom) : nullptr;
	if (!graph || graph->emit_distinct || graph->limit >= 0) {
		return;
	}
	graph->emit_distinct = true;
	if (!weighs) {
		// A DISTINCT, or aggregates that ignore copies: one row per distinct tuple is all there is to it. Nothing
		// may be added to the columns on the way: a DISTINCT passes its child's columns on, so one more column
		// under it would be one more column in its result (and one more to tell rows apart by).
		return;
	}
	// the weight column joins the graph's output and is routed up
	const auto child_out_before = ChildColumns(chain);
	graph->emit_weights = true;
	graph->ResolveOperatorTypes();
	const auto weight = RouteWeightUp(chain, child_out_before, ColumnBinding(graph->result_index, ProjectionIndex(1)));
	WeighAggregates(optimizer.context, consumer, uses, weight);
}

//===--------------------------------------------------------------------===//
// Several consumers of one graph: the readers of a shared join output
//===--------------------------------------------------------------------===//
// `count(*), count(DISTINCT a.x)` has two consumers. DuckDB computes the join once, into a materialized CTE (it
// names it __aggregate_cte_N), and gives each aggregate a reader: a grouping on x for the DISTINCT one, a plain
// aggregate for the other. A graph under that CTE has no consumer above it that the rules above could read, so it
// asked every pair and wrote every copy of every surviving tuple into the CTE, whatever the readers did with them.
// Here the readers are read together, and the graph gets what ALL of them can live with:
//   - each reads the set of its input rows (DISTINCT, min, max ...) and all of them read one side: that side is
//     existential, as for one such consumer, and each of its members stops at its first confirmed tuple;
//   - each ignores copies: one row per distinct tuple;
//   - one counts copies (count, sum, avg): the multiplicity becomes one more column of the CTE, every reader's
//     scan gains it, and the counting readers' aggregates take it;
//   - one wants the rows themselves (list, a window, a join, the query's own output): nothing changes.
// The same holds for a CTE the query declares MATERIALIZED when AI CTEs are not inlined.

namespace {
//! One reader of the CTE: its scan, the consumer of the scan's rows and the row-wise operators between them.
struct AICTEReader {
	LogicalCTERef *ref = nullptr;
	LogicalOperator *consumer = nullptr;
	vector<LogicalOperator *> chain; //! top down: the consumer's child first, the scan's parent last
	vector<AIWeightUse> uses;
	bool weighs = false;
};
} // namespace

//! Every path from `op` down to a scan of the CTE `cte_index`.
static void CollectCTEScans(LogicalOperator &op, TableIndex cte_index, vector<LogicalOperator *> &path,
                            vector<vector<LogicalOperator *>> &found) {
	path.push_back(&op);
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF && op.Cast<LogicalCTERef>().cte_index == cte_index) {
		found.push_back(path);
	}
	for (auto &child : op.children) {
		CollectCTEScans(*child, cte_index, path, found);
	}
	path.pop_back();
}

void AIJoinRewrite::TryWeighCTEReaders(LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_MATERIALIZED_CTE || op.children.size() != 2) {
		return;
	}
	auto &cte = op.Cast<LogicalMaterializedCTE>();
	// the definition: row-wise operators over a graph nothing has claimed yet
	vector<LogicalOperator *> def_chain;
	auto *def_bottom = RowWiseChain(op.children[0].get(), def_chain);
	auto *graph = def_bottom ? LogicalAIFactorGraph::TryCast(*def_bottom) : nullptr;
	if (!graph || graph->emit_distinct || graph->limit >= 0 || graph->existential_side != DConstants::INVALID_INDEX) {
		return;
	}
	// the readers: each scan's rows must reach an aggregate or a DISTINCT through row-wise operators only
	vector<LogicalOperator *> path;
	vector<vector<LogicalOperator *>> scans;
	CollectCTEScans(*op.children[1], cte.table_index, path, scans);
	if (scans.empty()) {
		return;
	}
	vector<AICTEReader> readers;
	bool any_weighs = false;
	for (auto &scan_path : scans) {
		AICTEReader reader;
		reader.ref = &scan_path.back()->Cast<LogicalCTERef>();
		idx_t at = scan_path.size() - 1;
		while (at > 0) {
			auto &parent = *scan_path[at - 1];
			if (parent.type != LogicalOperatorType::LOGICAL_PROJECTION &&
			    parent.type != LogicalOperatorType::LOGICAL_FILTER) {
				break;
			}
			if (AIOperatorHasVolatileNonAI(parent)) {
				return;
			}
			reader.chain.insert(reader.chain.begin(), &parent);
			at--;
		}
		if (at == 0) {
			return; // the scan's rows are the query's own output
		}
		reader.consumer = scan_path[at - 1];
		if (!ClassifyConsumer(*reader.consumer, reader.uses, reader.weighs)) {
			return;
		}
		any_weighs = any_weighs || reader.weighs;
		readers.push_back(std::move(reader));
	}
	// One side for all of them? Each reader has to read the SET of its rows (the stricter test of the SEMI
	// conversion: an existential side hands over some surviving tuple per member, not each of them once), and what
	// they read, followed down through the CTE's columns into the definition, has to come from that side alone.
	{
		const auto ref_width = readers[0].ref->chunk_types.size();
		vector<bool> column_read(ref_width, false);
		bool sets_only = true;
		for (auto &reader : readers) {
			BindingSet needed;
			bool saw_ai = false;
			if (!ConsumerIsDuplicateInsensitive(*reader.consumer, needed, saw_ai) || needed.Empty()) {
				sets_only = false;
				break;
			}
			auto *bottom = FollowNeededDown(reader.consumer->children[0].get(), needed);
			if (bottom != reader.ref) {
				sets_only = false;
				break;
			}
			for (auto &binding : needed.v) {
				if (binding.table_index != reader.ref->table_index || binding.column_index.GetIndex() >= ref_width) {
					sets_only = false;
					break;
				}
				column_read[binding.column_index.GetIndex()] = true;
			}
		}
		const auto def_out = op.children[0]->GetColumnBindings();
		if (sets_only && def_out.size() == ref_width) {
			BindingSet needed;
			for (idx_t i = 0; i < ref_width; i++) {
				if (column_read[i]) {
					needed.Add(def_out[i]);
				}
			}
			if (FollowNeededDown(op.children[0].get(), needed) == graph && MarkExistentialSide(*graph, needed)) {
				return;
			}
		}
	}
	if (!any_weighs) {
		graph->emit_distinct = true; // every reader ignores copies: nothing is added to anyone's columns
		return;
	}
	// The multiplicity becomes the CTE's last column. That needs the definition to end in it: a region in the
	// chain puts its own result column behind its child's, and the readers address the CTE's columns by position.
	// And no reader may pass the new column on as part of its result: a DISTINCT with no projection below it would.
	for (auto *def_op : def_chain) {
		if (LogicalAIRegion::TryCast(*def_op)) {
			return;
		}
	}
	const auto def_width = op.children[0]->GetColumnBindings().size();
	for (auto &reader : readers) {
		if (reader.ref->chunk_types.size() != def_width) {
			return;
		}
		bool projected = false;
		for (auto *chain_op : reader.chain) {
			projected = projected || chain_op->type == LogicalOperatorType::LOGICAL_PROJECTION;
		}
		if (reader.consumer->type == LogicalOperatorType::LOGICAL_DISTINCT && !projected) {
			return;
		}
	}
	const auto def_before = ChildColumns(def_chain);
	graph->emit_distinct = true;
	graph->emit_weights = true;
	graph->ResolveOperatorTypes();
	const auto def_weight =
	    RouteWeightUp(def_chain, def_before, ColumnBinding(graph->result_index, ProjectionIndex(1)));
	D_ASSERT(op.children[0]->GetColumnBindings().back() == def_weight);
	(void)def_weight;
	cte.column_count++;
	for (auto &reader : readers) {
		const auto before = ChildColumns(reader.chain);
		reader.ref->chunk_types.push_back(LogicalType::BIGINT);
		reader.ref->bound_columns.push_back(Identifier("__ai_multiplicity"));
		reader.ref->ResolveOperatorTypes();
		const ColumnBinding scan_weight(reader.ref->table_index, ProjectionIndex(def_width));
		if (!reader.weighs) {
			for (idx_t i = reader.chain.size(); i-- > 0;) {
				reader.chain[i]->ResolveOperatorTypes(); // a filter passes the new column on; the consumer ignores it
			}
			reader.consumer->ResolveOperatorTypes();
			continue;
		}
		const auto weight = RouteWeightUp(reader.chain, before, scan_weight);
		WeighAggregates(optimizer.context, *reader.consumer, reader.uses, weight);
	}
}

void AIJoinRewrite::SemiConvertSweep(LogicalOperator &op) {
	for (auto &child : op.children) {
		SemiConvertSweep(*child);
	}
	if (TrySemiConvertForConsumer(op)) {
		semi_converted = true;
	}
}

unique_ptr<LogicalOperator> AIJoinRewrite::Optimize(unique_ptr<LogicalOperator> op) {
	// ai_join_factorize: 'off' keeps the region above the join unchanged; 'pushdown' (and, until
	// Stage 6 lands the factor representation, 'factor' too) enables the push-below + semi-convert.
	const string mode = AIVarcharSetting(optimizer.context, "ai_join_factorize", "factor");
	if (mode == "off") {
		return op;
	}
	factor_mode = mode == "factor";
	// DISTINCT/aggregate consumers first: an INNER converted to SEMI no longer needs (or allows) the region
	// push-below -- the SEMI already never fans out, so the region above it folds survivors with no expand.
	// The push-below moves a region (and its appended result column) under a join side, and the SEMI conversion
	// narrows a join: both shift positions in ancestors' maps. Filter/order maps are fixed where each rewrite
	// happens (RemapParentPositionalMaps, TrySemiConvertForConsumer); ancestor JOIN maps are remapped here.
	const PositionalMapSnapshot maps(*op, /*joins_only=*/true);
	SemiConvertSweep(*op);
	Rewrite(op, op);
	maps.Remap(*op);
	if (semi_converted) {
		op->ResolveOperatorTypes(); // the converted joins' output types shrank to the kept side
	}
	return op;
}

} // namespace duckdb
