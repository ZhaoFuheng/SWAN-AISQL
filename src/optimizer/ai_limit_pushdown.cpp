#include "optimizer/ai_limit_pushdown.hpp"

#include "plan/logical_ai_factor_graph.hpp"

#include "ai_settings.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/string_util.hpp"
#include "ai_dedup.hpp" // AISetFilterLimit
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/function/function_binder.hpp"
#include "optimizer/ai_filter_tree_build.hpp"
#include "duckdb/planner/bound_result_modifier.hpp" // BoundLimitNode / LimitNodeType
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "plan/logical_ai_region.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "ai_client.hpp" // AIConfig
#include "optimizer/ai_topn_pushdown.hpp"
#include "optimizer/semi_join_reducer.hpp" // AIExpressionHasVolatileNonAI

#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>

namespace duckdb {

static bool IsAIFilterWithEmbed(const Expression &e) {
	return e.GetExpressionType() == ExpressionType::BOUND_FUNCTION &&
	       e.Cast<BoundFunctionExpression>().Function().GetName() == "ai_function_with_embed";
}

unique_ptr<Expression> AILimitPushdown::BuildNode(vector<unique_ptr<Expression>> args) {
	auto &context = optimizer.context;
	auto &catalog = Catalog::GetSystemCatalog(context);
	auto &entry = catalog.GetEntry<ScalarFunctionCatalogEntry>(
	    context, QualifiedName(catalog.GetName(), Identifier::DefaultSchema(), "ai_function_with_embed"));
	FunctionBinder function_binder(context);
	ErrorData error;
	return function_binder.BindScalarFunction(entry, std::move(args), error);
}

//! After a LIMIT k lands in an evaluation above, eager speculative leaf work below it cannot pay
//! off (the k-bounded evaluation above is strictly cheaper): mark every speculative leaf node in
//! the subtree to stand down (pass rows through with no embeds, no calls).
static void StandDownSpeculativeBelow(LogicalOperator &op) {
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *child) {
		if (*child) {
			AISetSpeculativeStandDown(**child);
		}
	});
	for (auto &c : op.children) {
		StandDownSpeculativeBelow(*c);
	}
}

bool AILimitPushdown::ApplyLimit(LogicalOperator &filter_op, int64_t k) {
	auto &filter = filter_op.Cast<LogicalFilter>();

	// The node's early-stop counts rows that pass the node's whole tree, so it equals the filter result
	// ONLY when the node decides the entire filter. If any other predicate sits above the node it can cut
	// the surviving rows below k -> correctness requires the node to be the SOLE filter predicate. (Base-
	// column relational predicates are already at the scan by now; FILTER_PUSHDOWN ran long before us.)

	// Case 1: an ai_function_with_embed node already exists (e.g. the reorder rewrite built one).
	for (auto &expr : filter.expressions) {
		if (IsAIFilterWithEmbed(*expr)) {
			if (filter.expressions.size() == 1) {
				AISetFilterLimit(*expr, k);
				StandDownSpeculativeBelow(*filter.children[0]);
				return true;
			}
			return false; // other predicates filter above the node -> pushing the limit could return < k
		}
	}

	// Case 2: build one combined ai_function_with_embed node covering EVERY predicate. A single non-AI
	// conjunct would filter above the early-stop -> bail rather than risk returning < k.
	vector<Expression *> exprs;
	for (auto &expr : filter.expressions) {
		exprs.push_back(expr.get());
	}
	auto node = BuildCombinedNode(exprs);
	if (!node) {
		return false; // a non-AI conjunct / unbakeable leaf / bind failure: leave the plan untouched
	}
	AISetFilterLimit(*node, k);
	filter.expressions.clear();
	filter.expressions.push_back(std::move(node));
	filter_op.ResolveOperatorTypes();
	StandDownSpeculativeBelow(*filter.children[0]);
	return true;
}

// One combined ai_function_with_embed over the given boolean predicates (ANDed) -- the same construction the
// reorder rewrite (ai_predicate_rewrite) uses. Each predicate must be a convertible AI boolean tree
// (ai_filter / ai_classify =,IN / ai_score compare / ai_complete =); a lone leaf still benefits (the node's
// worker pool is what supports early termination). Null if any predicate is not convertible or binding fails.
unique_ptr<Expression> AILimitPushdown::BuildCombinedNode(const vector<Expression *> &exprs) {
	auto &context = optimizer.context;
	idx_t leaves = 0;
	for (auto *expr : exprs) {
		if (!AIIsMixedBoolean(*expr)) {
			return nullptr;
		}
		leaves += AICountMixedLeaves(*expr);
	}
	if (leaves == 0) {
		return nullptr;
	}
	vector<AIMixedLeaf> leaf_list;
	vector<unique_ptr<AIFilterTreeNode>> subtrees;
	for (auto *expr : exprs) {
		subtrees.push_back(AIBuildMixedTree(*expr, leaf_list));
	}
	unique_ptr<AIFilterTreeNode> tree = subtrees.size() == 1
	                                        ? std::move(subtrees[0])
	                                        : AIFilterTreeNode::Op(AIFilterTreeType::AND_OP, std::move(subtrees));
	const string tree_str = AIFilterTreeSerialize(*tree);
	const idx_t m = leaf_list.size();

	// Per leaf: the scalar-exact call prompt, the (feat_pred, feat_input) MLP split, and the joined meta_str.
	vector<unique_ptr<Expression>> call_prompts, feat_pred, feat_input;
	string meta_str;
	if (!AIBuildMixedLeafArgs(context, leaf_list, call_prompts, feat_pred, feat_input, meta_str)) {
		return nullptr; // a leaf was not bakeable
	}

	// ai_function_with_embed(tree_str, call_0..m-1, pred_0..m-1, input_0..m-1, meta_str).
	vector<unique_ptr<Expression>> args;
	args.reserve(2 + 3 * m);
	args.push_back(make_uniq<BoundConstantExpression>(Value(tree_str)));
	for (idx_t j = 0; j < m; j++) {
		args.push_back(std::move(call_prompts[j]));
	}
	for (idx_t j = 0; j < m; j++) {
		args.push_back(std::move(feat_pred[j]));
	}
	for (idx_t j = 0; j < m; j++) {
		args.push_back(std::move(feat_input[j]));
	}
	args.push_back(make_uniq<BoundConstantExpression>(Value(meta_str)));
	return BuildNode(std::move(args));
}

// Stage-3 shape: the filter's AI predicate was hoisted into an AI region below it (Filter[colref] ->
// Region[call]). Push k into the REGION instead: its count-weighted Sink early-stop halts evaluation once the
// passing reps' buffered rows sum to >= k, broadcasting the undecided rest as false -- the filter above then
// keeps exactly the first k passers (the same mechanism as the above-join region + limit compose). A scalar
// call is first converted to the combined node (only the node path supports the early-stop).
bool AILimitPushdown::ApplyLimitToRegion(LogicalOperator &filter_op, int64_t k) {
	auto &filter = filter_op.Cast<LogicalFilter>();
	if (filter.expressions.size() != 1 || filter.children.size() != 1) {
		return false;
	}
	auto *region_ptr = LogicalAIRegion::TryCast(*filter.children[0]);
	if (!region_ptr) {
		return false;
	}
	auto &region = *region_ptr;
	if (region.expressions.empty()) {
		return false;
	}
	if (region.limit >= 0) {
		// the region took the LIMIT when it was built (AIRegionRewrite): the speculative leaves below it stand
		// down as they do under a node that takes it here
		StandDownSpeculativeBelow(*region.children[0]);
		return false;
	}
	// The filter's sole predicate must be exactly the region's appended result column.
	auto &pred = *filter.expressions[0];
	if (pred.GetExpressionType() != ExpressionType::BOUND_COLUMN_REF) {
		return false;
	}
	auto &binding = pred.Cast<BoundColumnRefExpression>().Binding();
	if (binding.table_index.index != region.region_index.index || binding.column_index.GetIndex() != 0) {
		return false;
	}
	auto &call = region.expressions[0];
	if (IsAIFilterWithEmbed(*call)) {
		AISetFilterLimit(*call, k);
		StandDownSpeculativeBelow(*region.children[0]);
		region.limit = k;
		return true;
	}
	auto node = BuildCombinedNode({call.get()});
	if (!node) {
		return false;
	}
	AISetFilterLimit(*node, k);
	region.expressions[0] = std::move(node); // BOOLEAN, same as the scalar it replaces -> types unchanged
	region.limit = k;
	return true;
}

// The column a projection output refers to, when the projection keeps it as a column: a plain column
// reference, or one wrapped in DuckDB's compressed-materialization functions (`__internal_compress_*` /
// `__internal_decompress_*`) or in a cast from one integer type to another (how it narrows an integer column),
// which are injective, so distinct counts over the wrapped column equal distinct counts over the column itself.
// Null for anything else (a computed value could merge distinct inputs).
static const BoundColumnRefExpression *ProjectedColumn(const Expression &expr) {
	const Expression *e = &expr;
	while (e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		auto &fn = e->Cast<BoundFunctionExpression>();
		if (BoundCastExpression::IsCast(*e)) {
			// an integer cast keeps the value or fails; TRY_CAST makes NULL of what does not fit and can merge rows
			if (BoundCastExpression::IsTryCast(fn) || !BoundCastExpression::SourceType(fn).IsIntegral() ||
			    !BoundCastExpression::TargetType(fn).IsIntegral()) {
				return nullptr;
			}
			e = &BoundCastExpression::Child(fn);
			continue;
		}
		const string name(fn.Function().GetName().c_str());
		if (fn.GetChildren().size() != 1 || (!StringUtil::StartsWith(name, "__internal_compress_") &&
		                                     !StringUtil::StartsWith(name, "__internal_decompress_"))) {
			return nullptr;
		}
		e = fn.GetChildren()[0].get();
	}
	if (e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return nullptr;
	}
	return &e->Cast<BoundColumnRefExpression>();
}

bool AILimitPushdown::TryPushThroughDistinct(LogicalOperator &distinct_op, int64_t k) {
	if (distinct_op.children.size() != 1) {
		return false;
	}
	// The keys of the set the LIMIT takes k rows of: a plain DISTINCT's targets (every input column when it names
	// none), or the groups of a GROUP BY that computes no aggregate, which is the same set written another way.
	vector<ColumnBinding> keys;
	if (distinct_op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
		auto &distinct = distinct_op.Cast<LogicalDistinct>();
		if (distinct.distinct_type != DistinctType::DISTINCT || distinct.order_by) {
			return false; // DISTINCT ON picks a row per key by order: not a plain set
		}
		if (!distinct.distinct_targets.empty()) {
			for (auto &target : distinct.distinct_targets) {
				auto *col = ProjectedColumn(*target);
				if (!col) {
					return false;
				}
				keys.push_back(col->Binding());
			}
		} else {
			keys = distinct.children[0]->GetColumnBindings();
		}
	} else if (distinct_op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &aggregate = distinct_op.Cast<LogicalAggregate>();
		if (!aggregate.expressions.empty() || aggregate.groups.empty() || aggregate.grouping_sets.size() > 1 ||
		    !aggregate.grouping_functions.empty()) {
			return false;
		}
		for (auto &group : aggregate.groups) {
			auto *col = ProjectedColumn(*group);
			if (!col) {
				return false;
			}
			keys.push_back(col->Binding());
		}
	} else {
		return false;
	}
	// Map the keys down through the projections to what the DISTINCT sits on.
	reference<LogicalOperator> cur = *distinct_op.children[0];
	while (cur.get().type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get().children.size() == 1) {
		auto &proj = cur.get().Cast<LogicalProjection>();
		for (auto &key : keys) {
			if (key.table_index.index != proj.table_index.index ||
			    key.column_index.GetIndex() >= proj.expressions.size()) {
				return false;
			}
			auto *col = ProjectedColumn(*proj.expressions[key.column_index.GetIndex()]);
			if (!col) {
				return false;
			}
			key = col->Binding();
		}
		cur = *cur.get().children[0];
	}
	// positions of the keys among `bindings`, the first `width` of which may be a key
	auto positions = [&](const vector<ColumnBinding> &bindings, idx_t width, vector<idx_t> &cols) {
		for (auto &key : keys) {
			const auto at = std::find(bindings.begin(), bindings.begin() + NumericCast<int64_t>(width), key);
			if (at == bindings.begin() + NumericCast<int64_t>(width)) {
				return false;
			}
			cols.push_back(NumericCast<idx_t>(at - bindings.begin()));
		}
		return true;
	};
	if (auto *graph = LogicalAIFactorGraph::TryCast(cur.get())) {
		// A semantic join: only confirmed tuples are emitted, so k distinct key values among them are k rows of
		// the DISTINCT. The keys are columns of the sides (the graph's result and weight columns come after them).
		if (graph->limit >= 0) {
			return false;
		}
		idx_t side_columns = 0;
		for (auto &side : graph->children) {
			side_columns += side->GetColumnBindings().size();
		}
		vector<idx_t> cols;
		if (!positions(graph->GetColumnBindings(), side_columns, cols)) {
			return false;
		}
		graph->limit = k;
		graph->limit_distinct_cols = std::move(cols);
		return true;
	}
	if (cur.get().type != LogicalOperatorType::LOGICAL_FILTER || cur.get().children.size() != 1) {
		return false;
	}
	auto *region = LogicalAIRegion::TryCast(*cur.get().children[0]);
	if (!region || region->children.size() != 1) {
		return false;
	}
	// The keys must be columns of the region's CHILD (the filter passes them through unchanged); the region's
	// own result column is never a DISTINCT key worth counting.
	const auto child_bindings = region->children[0]->GetColumnBindings();
	vector<idx_t> cols;
	if (!positions(child_bindings, child_bindings.size(), cols)) {
		return false;
	}
	if (!ApplyLimitToRegion(cur.get(), k)) {
		return false;
	}
	region->limit_distinct_cols = std::move(cols);
	return true;
}

bool AILimitPushdown::TryPushBelowPreservingJoin(LogicalOperator &join_op, int64_t k) {
	if (join_op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
	    join_op.type != LogicalOperatorType::LOGICAL_ANY_JOIN) {
		return false;
	}
	// A one-sided outer join drives its output purely from the preserved side (each such row yields >=1
	// output row, in preserved-side order), so early-stopping that side after k passers keeps the same
	// first-k output rows. LEFT/SINGLE preserve the left child, RIGHT the right. FULL OUTER is excluded:
	// its other-side unmatched rows are independent of the AI filter (result-preservation risk), and a
	// WHERE ai_filter(a) over a FULL OUTER stays ABOVE the join anyway (handled by the above-join path).
	// Inner/semi/anti/mark preserve no side (a passer can produce 0 output rows).
	const JoinType jt = join_op.Cast<LogicalJoin>().join_type;
	vector<idx_t> preserved;
	if (jt == JoinType::LEFT || jt == JoinType::SINGLE) {
		preserved.push_back(0);
	} else if (jt == JoinType::RIGHT) {
		preserved.push_back(1);
	} else {
		return false;
	}
	// Descend the preserved side through row-preserving projections to its AI filter and push the limit
	// there. ApplyLimit still requires the node to be that filter's sole predicate, and reaching the join
	// through projections only (in Visit) guarantees nothing filters the join output above the node.
	for (const idx_t ci : preserved) {
		if (ci >= join_op.children.size()) {
			continue;
		}
		reference<LogicalOperator> cur = *join_op.children[ci];
		while (cur.get().type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get().children.size() == 1) {
			cur = *cur.get().children[0];
		}
		if (cur.get().type == LogicalOperatorType::LOGICAL_FILTER &&
		    (ApplyLimit(cur.get(), k) || ApplyLimitToRegion(cur.get(), k))) {
			return true;
		}
	}
	return false;
}

//! Does any expression in this subtree call an AI function (scalar or folded node)?
static bool SubtreeHasAICall(const LogicalOperator &op) {
	for (auto &expr : op.expressions) {
		bool found = false;
		std::function<void(const Expression &)> walk = [&](const Expression &e) {
			if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
				const auto &name = e.Cast<BoundFunctionExpression>().Function().GetName();
				if (name == "ai_filter" || name == "ai_classify" || name == "ai_score" || name == "ai_complete" ||
				    name == "ai_function_with_embed") {
					found = true;
					return;
				}
			}
			ExpressionIterator::EnumerateChildren(e, [&](const Expression &c) { walk(c); });
		};
		walk(*expr);
		if (found) {
			return true;
		}
	}
	if (LogicalAIRegion::Is(op) || LogicalAIFactorGraph::Is(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeHasAICall(*child)) {
			return true;
		}
	}
	return false;
}

//! Cap the AI-bearing side of a cross product with its own LIMIT k. Only the side that actually
//! carries an AI call is capped: this is an AI-aware rewrite, and capping a plain relation would
//! change which rows an unordered LIMIT happens to return for no benefit.
bool AILimitPushdown::TryPushBelowCrossProduct(LogicalOperator &cross_op, int64_t k) {
	if (cross_op.children.size() != 2) {
		return false;
	}
	bool pushed = false;
	for (idx_t ci = 0; ci < 2; ci++) {
		if (!SubtreeHasAICall(*cross_op.children[ci])) {
			continue;
		}
		// The limit has to land BELOW the AI region, not above it. The region is a blocking
		// operator: it consumes its whole input, folds it to distinct values and evaluates the
		// model before emitting a single row, so a LIMIT above it stops nothing -- the calls are
		// already paid for. Capping its INPUT is what makes the scan stop early.
		//
		// Sound only while the path down to the region is projections: the region then emits one
		// row per input row, so k inputs yield k outputs, and k outputs on one side of a cross
		// product yield at least k output rows whenever the other side is non-empty (and when it
		// is empty the result is empty either way). A FILTER anywhere on that path would break it
		// -- k inputs could leave fewer than k survivors -- so the walk stops at anything else.
		reference<unique_ptr<LogicalOperator>> cur = cross_op.children[ci];
		while (cur.get()->type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get()->children.size() == 1) {
			cur = cur.get()->children[0];
		}
		auto *region = LogicalAIRegion::TryCast(*cur.get());
		if (!region || region->children.size() != 1 ||
		    region->children[0]->type == LogicalOperatorType::LOGICAL_LIMIT) {
			continue;
		}
		auto capped = make_uniq<LogicalLimit>(BoundLimitNode::ConstantValue(k), BoundLimitNode());
		capped->children.push_back(std::move(region->children[0]));
		capped->ResolveOperatorTypes();
		region->children[0] = std::move(capped);
		pushed = true;
	}
	return pushed;
}

//! Does the expression read only these columns (and constants)?
static bool ReadsOnlyColumns(const Expression &expr, const vector<ColumnBinding> &columns) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &ref = expr.Cast<BoundColumnRefExpression>();
		return ref.Depth() == 0 && std::find(columns.begin(), columns.end(), ref.Binding()) != columns.end();
	}
	bool ok = true;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (ok && !ReadsOnlyColumns(child, columns)) {
			ok = false;
		}
	});
	return ok;
}

//! A column whose values DuckDB's sort orders for certain: the scalar types. A nested or extension type is left
//! out of the tie-break below (the sort would have to take it apart, and not every such type can be).
static bool SortsPlainly(const LogicalType &type) {
	if (type.IsNumeric() || type.IsTemporal()) {
		return true;
	}
	switch (type.id()) {
	case LogicalTypeId::BOOLEAN:
	case LogicalTypeId::VARCHAR:
	case LogicalTypeId::BLOB:
	case LogicalTypeId::UUID:
	case LogicalTypeId::ENUM:
	case LogicalTypeId::INTERVAL:
		return true;
	default:
		return false;
	}
}

optional_ptr<LogicalOperator> AIOrderedLimitFilter(LogicalOperator &top_n_op, vector<unique_ptr<Expression>> &keys,
                                                   vector<reference<LogicalProjection>> *projections) {
	if (top_n_op.type != LogicalOperatorType::LOGICAL_TOP_N || top_n_op.children.size() != 1) {
		return nullptr;
	}
	auto &top_n = top_n_op.Cast<LogicalTopN>();
	// ai_leaf_lookahead = 0 keeps the waves, which stop at whichever k passers they find first
	if (top_n.limit == 0 || AIConfig::Get().leaf_lookahead == 0) {
		return nullptr;
	}
	const idx_t most = NumericCast<idx_t>(NumericLimits<int64_t>::Maximum());
	if (top_n.limit > most || top_n.offset > most - top_n.limit) {
		return nullptr;
	}
	keys.clear();
	for (auto &order : top_n.orders) {
		keys.push_back(order.expression->Copy());
	}
	reference<LogicalOperator> cur = *top_n.children[0];
	while (cur.get().type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get().children.size() == 1) {
		auto &projection = cur.get().Cast<LogicalProjection>();
		// a SELECT-list expression that draws a value (nextval, random()) is evaluated once for every row that
		// passes, in the order the rows arrive: over a region that stops early, in another order, it would draw
		// fewer values and hand other ones to the rows returned
		for (auto &expr : projection.expressions) {
			if (AIExpressionHasVolatileNonAI(*expr)) {
				return nullptr;
			}
		}
		for (auto &key : keys) {
			if (!AISubstituteProjection(key, projection)) {
				return nullptr;
			}
		}
		if (projections) {
			projections->push_back(projection);
		}
		cur = *cur.get().children[0];
	}
	if (cur.get().type != LogicalOperatorType::LOGICAL_FILTER || cur.get().children.size() != 1) {
		return nullptr;
	}
	// every key is a plain, repeatable expression over the rows the predicate is asked about: the input of the
	// filter, or of the region below it, whose own column is a model answer. A key that calls an AI function
	// itself is none (an embedding too: sorted first, it would be computed for the rows the predicate rejects).
	// Nor is a key that can raise an error (CAST(txt AS INTEGER)): the plan as written computes it for the rows
	// that pass, the sort below would compute it for the rows the predicate rejects too, and a query that returns
	// rows would fail on a value it never had to read
	auto &input = *cur.get().children[0];
	const auto *region = LogicalAIRegion::TryCast(input);
	const auto columns =
	    region && region->children.size() == 1 ? region->children[0]->GetColumnBindings() : input.GetColumnBindings();
	for (auto &key : keys) {
		if (key->IsVolatile() || AIExpressionHasAICall(*key) || AIExpressionCanThrowNonAI(*key, true) ||
		    !ReadsOnlyColumns(*key, columns)) {
			return nullptr;
		}
	}
	return &cur.get();
}

//! Does the expression read this column?
static bool ReadsColumn(const Expression &expr, const ColumnBinding &column) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		return expr.Cast<BoundColumnRefExpression>().Binding() == column;
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && ReadsColumn(child, column)) {
			found = true;
		}
	});
	return found;
}

static void ReplaceColumn(unique_ptr<Expression> &expr, const ColumnBinding &column, const Expression &by) {
	if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		if (expr->Cast<BoundColumnRefExpression>().Binding() == column) {
			expr = by.Copy();
		}
		return;
	}
	ExpressionIterator::EnumerateChildren(*expr,
	                                      [&](unique_ptr<Expression> &child) { ReplaceColumn(child, column, by); });
}

// Without a LIMIT above, a filter's only predicate of ONE call that is more than the call (`NOT ai_filter(x)`,
// `ai_classify(x, ..) = 'red'`, `COALESCE(ai_filter(x), true)`) is planned as the bare call in the region and the
// rest of the predicate in the filter over it: the region cannot count passing rows, it does not know which pass.
// Under a plain LIMIT the region pass builds a node of one leaf that evaluates the whole predicate
// (AIRegionRewrite::HoistAICalls); this builds the same node afterwards, from the predicate with the call put
// back in, for a region that is about to take an ordered LIMIT. Declined (the plan is untouched) when the node
// cannot be built or the predicate draws a value (random()).
unique_ptr<Expression> AILimitPushdown::WholePredicateNode(const Expression &predicate, const LogicalAIRegion &region) {
	const ColumnBinding result(region.region_index, ProjectionIndex(0));
	auto whole = predicate.Copy();
	ReplaceColumn(whole, result, *region.expressions[0]);
	if (AIExpressionHasVolatileNonAI(*whole)) {
		return nullptr;
	}
	AIMixedLeaf leaf;
	if (AIDetectMixedLeaf(*whole, leaf)) {
		vector<AIMixedLeaf> leaves {leaf};
		return AIBuildMixedNode(optimizer.context, *AIFilterTreeNode::Leaf(0), leaves);
	}
	if (AIIsMixedBoolean(*whole) && AICountMixedLeaves(*whole) > 0) {
		vector<AIMixedLeaf> leaves;
		const auto tree = AIBuildMixedTree(*whole, leaves);
		return AIBuildMixedNode(optimizer.context, *tree, leaves);
	}
	return nullptr;
}

// ORDER BY <plain keys> LIMIT k over a filter whose predicate a region evaluates:
//
//   TOP_N(keys, k, offset)              TOP_N(keys, k, offset)       unchanged: orders the k + offset rows it gets
//     PROJECTION*                         PROJECTION*
//       FILTER(#result)          =>         FILTER(#result)
//         REGION[call]                        REGION[node, LIMIT k + offset, in order]
//           input                               ORDER BY keys, the input's other columns
//                                                 input
//
// As DuckDB plans it the region asks about every row and the top-N keeps k of those that pass. The keys read no
// model answer, so the rows can be put in key order BEFORE they are asked about: the k + offset passers the top-N
// would keep are then the first k + offset passers of the sorted input, and a region that serves a LIMIT by row
// returns exactly those (the decided prefix, AILeafRegionState::AdvanceLimitFrontier), having asked about the
// rows before the last of them and no others. The top-N stays where it is: it skips the offset and hands the rows
// on in the order asked for.
//
// Unlike a plain LIMIT, which any k passers answer, this one has a single answer, so the region is told
// (limit_in_order) and serves it by row in every shape; with ai_leaf_lookahead = 0, which keeps the waves, the plan
// is left as it was. The sort lists the input's other columns after the keys, so that rows which tie on the keys
// arrive in one order however the scan's threads delivered them, and two runs ask about the same rows.
//
// The filter's predicate is the region's result column, or one expression around it (see WholePredicateNode);
// in the second form the region's column changes from the call's answer to the predicate's, so nothing but the
// filter may read it.
//
// Left alone: a key that reads a model answer or a volatile expression (every row has to be scored, or sorted
// once); a key that can raise an error, and a SELECT-list expression that draws a value (AIOrderedLimitFilter:
// the sort would evaluate the first on rows the predicate rejects, the early stop would evaluate the second on
// fewer rows); a top-N over anything but the filter of a region's result, through projections (a join, a
// DISTINCT, an aggregate, a factor graph or a predicate DuckDB evaluates itself in between); a node of several
// predicates above a join (see below).
bool AILimitPushdown::TryOrderedLimit(LogicalOperator &top_n_op) {
	vector<unique_ptr<Expression>> keys;
	vector<reference<LogicalProjection>> projections;
	auto filter_op = AIOrderedLimitFilter(top_n_op, keys, &projections);
	if (!filter_op || filter_op->expressions.size() != 1) {
		return false;
	}
	auto &top_n = top_n_op.Cast<LogicalTopN>();
	const int64_t k = NumericCast<int64_t>(top_n.limit + top_n.offset);
	auto &filter = filter_op->Cast<LogicalFilter>();
	auto *region = LogicalAIRegion::TryCast(*filter.children[0]);
	if (!region || region->children.size() != 1 || region->limit >= 0 || region->expressions.empty()) {
		return false;
	}
	const ColumnBinding result(region->region_index, ProjectionIndex(0));
	if (!ReadsColumn(*filter.expressions[0], result)) {
		return false;
	}
	// Above a join a node of several predicates stays as planned. By row, a predicate whose answer serves many of
	// the join's rows (one on a single table) is not always asked before the predicate of the pair, as it is when
	// the region sees all its rows at once, and where the LIMIT cannot be met the row order then makes more calls
	// than the plan as written (a pair predicate that never passes beside one on its left table: 120 calls for
	// 94). One predicate above a join asks about a prefix of the same distinct inputs, never more.
	if (region->above_join && IsAIFilterWithEmbed(*region->expressions[0]) &&
	    AILeafCount(region->expressions[0]->Cast<BoundFunctionExpression>()) > 1) {
		return false;
	}
	const auto columns = region->children[0]->GetColumnBindings();
	unique_ptr<Expression> whole;
	if (filter.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		// a predicate around the region's result: the region has to evaluate all of it, and its column then holds
		// another value, which no operator above the filter may be reading
		const auto emitted = filter.GetColumnBindings();
		if (projections.empty() && std::find(emitted.begin(), emitted.end(), result) != emitted.end()) {
			return false; // the column reaches the top-N's own readers
		}
		for (auto &projection : projections) {
			for (auto &expr : projection.get().expressions) {
				if (ReadsColumn(*expr, result)) {
					return false;
				}
			}
		}
		whole = WholePredicateNode(*filter.expressions[0], *region);
		if (!whole) {
			return false;
		}
	}
	if (whole) {
		region->expressions[0] = std::move(whole);
		filter.expressions[0] = make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, result);
	}
	// the filter now tests the region's result and nothing else, and the region's call is (or becomes) a node,
	// the form that can stop early
	if (!ApplyLimitToRegion(filter, k)) {
		return false;
	}
	auto &input = region->children[0];
	input->ResolveOperatorTypes();
	vector<BoundOrderByNode> orders;
	for (idx_t i = 0; i < keys.size(); i++) {
		orders.emplace_back(top_n.orders[i].type, top_n.orders[i].null_order, std::move(keys[i]));
	}
	const idx_t key_count = orders.size();
	for (idx_t c = 0; c < columns.size() && c < input->types.size(); c++) {
		bool is_key = false;
		for (idx_t i = 0; i < key_count && !is_key; i++) {
			auto &key = *orders[i].expression;
			is_key = key.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
			         key.Cast<BoundColumnRefExpression>().Binding() == columns[c];
		}
		if (!is_key && SortsPlainly(input->types[c])) {
			orders.emplace_back(OrderType::ASCENDING, OrderByNullType::NULLS_LAST,
			                    make_uniq<BoundColumnRefExpression>(input->types[c], columns[c]));
		}
	}
	auto order = make_uniq<LogicalOrder>(std::move(orders));
	if (input->has_estimated_cardinality) {
		order->SetEstimatedCardinality(input->estimated_cardinality);
	}
	order->children.push_back(std::move(input));
	order->ResolveOperatorTypes();
	region->children[0] = std::move(order);
	region->limit_in_order = true;
	region->ResolveOperatorTypes(); // its column may hold another type now, and its input is a new operator
	filter.ResolveOperatorTypes();
	return true;
}

void AILimitPushdown::Visit(unique_ptr<LogicalOperator> &op) {
	for (auto &child : op->children) {
		Visit(child);
	}
	if (op->type == LogicalOperatorType::LOGICAL_TOP_N) {
		TryOrderedLimit(*op);
		return;
	}
	if (op->type != LogicalOperatorType::LOGICAL_LIMIT || op->children.size() != 1) {
		return;
	}
	// every LIMIT's consumer may stop early, whatever its shape (OFFSET, an expression): the regions below serve
	// their calls in row order (LogicalAIRegion::under_limit) unless the push-down below gives them a limit of
	// their own
	MarkUnderLimit(*op->children[0]);
	auto &limit = op->Cast<LogicalLimit>();
	if (limit.limit_val.Type() != LimitNodeType::CONSTANT_VALUE) {
		return; // only a constant LIMIT k (not a percentage / expression)
	}
	// An OFFSET would need offset+k passers before we could stop; only handle offset 0 / unset for v1.
	if (limit.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
		if (limit.offset_val.GetConstantValue() != 0) {
			return;
		}
	} else if (limit.offset_val.Type() != LimitNodeType::UNSET) {
		return;
	}
	const int64_t k = static_cast<int64_t>(limit.limit_val.GetConstantValue());
	if (k <= 0) {
		return;
	}
	// Descend through row-preserving projections to the filter the LIMIT gates.
	reference<LogicalOperator> cur = *op->children[0];
	while (cur.get().type == LogicalOperatorType::LOGICAL_PROJECTION && cur.get().children.size() == 1) {
		cur = *cur.get().children[0];
	}
	if (auto *graph = LogicalAIFactorGraph::TryCast(cur.get())) {
		// The factor graph replaced the sole-predicate filter over the region, so the sole-predicate
		// soundness condition is inherent to the shape: only survivors are emitted. Push k so the
		// lazy/adaptive scheduler stops once k output rows are confirmed.
		if (graph->limit < 0) {
			graph->limit = k;
		}
	} else if (cur.get().type == LogicalOperatorType::LOGICAL_FILTER) {
		if (!ApplyLimit(cur.get(), k)) {
			ApplyLimitToRegion(cur.get(), k); // Filter[colref] over a region: see there
		}
	} else if (cur.get().type == LogicalOperatorType::LOGICAL_DISTINCT ||
	           cur.get().type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		// LIMIT k over a plain DISTINCT (or a GROUP BY without aggregates): k distinct passing tuples are enough,
		// so push "k distinct" into the region or the factor graph below (SWAN 2.0's
		// `SELECT DISTINCT name ... WHERE ai_filter(...) AND id IN (...) LIMIT 5`).
		TryPushThroughDistinct(cur.get(), k);
	} else if (cur.get().type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
		// A CROSS PRODUCT has no join condition, so every row of one side pairs with every row of the
		// other: the first k output rows need at most k rows from either side. Capping the AI-bearing
		// side with its own LIMIT k is therefore result-valid -- it can only lose output rows the
		// outer LIMIT was going to discard -- and it stops the evaluation at the SCAN, which is the
		// only thing that helps when the AI call sits in a PROJECTION rather than a filter (there is
		// no predicate to early-stop on). agent_bench Q1 classifies all 200 books to return 5 rows.
		TryPushBelowCrossProduct(cur.get(), k);
	} else if (cur.get().type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
	           cur.get().type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
		// LIMIT directly above a join (no filtering projection in between): push k into an AI filter on the
		// join's preserved side, where k passers still yield >=k join-output rows.
		TryPushBelowPreservingJoin(cur.get(), k);
	}
}

void AILimitPushdown::MarkUnderLimit(LogicalOperator &op) {
	// Every region below a LIMIT that didn't take a limit of its own: the consumer may stop early, so the
	// region shouldn't run ahead of it (see LogicalAIRegion::under_limit).
	if (auto *region = LogicalAIRegion::TryCast(op)) {
		if (region->limit < 0) {
			region->under_limit = true;
		}
	}
	for (auto &child : op.children) {
		MarkUnderLimit(*child);
	}
}

unique_ptr<LogicalOperator> AILimitPushdown::Optimize(unique_ptr<LogicalOperator> op) {
	if (!AIBoolSetting(optimizer.context, "ai_limit", true)) {
		return op;
	}
	Visit(op);
	return op;
}

} // namespace duckdb
