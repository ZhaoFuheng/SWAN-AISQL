#include "optimizer/ai_predicate_rewrite.hpp"

#include "ai_settings.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/string_util.hpp"
#include "filter_tree_order.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/function_binder.hpp"
#include "optimizer/ai_filter_tree_build.hpp"
#include "optimizer/semi_join_reducer.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>

namespace duckdb {

unique_ptr<Expression> AIPredicateRewrite::BuildPredicateCall(vector<unique_ptr<Expression>> args) {
	auto &context = optimizer.context;
	auto &catalog = Catalog::GetSystemCatalog(context);
	auto &entry = catalog.GetEntry<ScalarFunctionCatalogEntry>(
	    context, QualifiedName(catalog.GetName(), Identifier::DefaultSchema(), "ai_function_with_embed"));
	FunctionBinder function_binder(context);
	ErrorData error;
	return function_binder.BindScalarFunction(entry, std::move(args), error);
}

//! Does `expr` ask the model itself: a call of ours inside it (a speculative copy asks nothing)?
static bool AsksModel(const Expression &expr) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		const auto &name = expr.Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName();
		if (StringUtil::StartsWith(name, "ai_")) {
			return true;
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && AsksModel(child)) {
			found = true;
		}
	});
	return found;
}

//! Does `expr` read columns of two tables or more?
static bool ReadsSeveralTables(const Expression &expr) {
	vector<TableIndex> tables;
	std::function<void(const Expression &)> walk = [&](const Expression &e) {
		if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
			const auto table = e.Cast<BoundColumnRefExpression>().Binding().table_index;
			if (std::find(tables.begin(), tables.end(), table) == tables.end()) {
				tables.push_back(table);
			}
			return;
		}
		ExpressionIterator::EnumerateChildren(e, [&](const Expression &child) { walk(child); });
	};
	walk(expr);
	return tables.size() > 1;
}

//! The folded node must never share a conjunction with the relational remainder: DuckDB's filter
//! evaluates a conjunction through an AdaptiveFilter that permutes conjunct order (and explores
//! randomly), so `ai_node AND id IN (...)` can run the LLM node FIRST over every row of the chunk when
//! the IN-list is only an "optional" scan filter -- 2,200 calls for a 10-row answer on MOVIE. A filter
//! of its own above the relational filter makes the order structural, and it is exactly the all-AI
//! filter the region placement wants.
//! A conjunct that asks the model about a PAIR but is no leaf of the node (`ai_filter(a.x, c.y) OR a.k < c.k`: the
//! answer is needed for some pairs only) goes the other way, into a filter above the node: nothing orders it
//! against the node's leaves, and below the node it was asked for every pair the node then removed (62 calls where
//! the plan as written, which asks a predicate that fails every pair first, makes 35). One that reads a single
//! table stays below with the remainder, where the plan as written has it: a predicate on one table runs before
//! the predicates on the join.
void AIPredicateRewrite::InstallAINode(unique_ptr<LogicalOperator> &filter_slot, unique_ptr<Expression> node,
                                       vector<unique_ptr<Expression>> keep_exprs) {
	auto &filter = filter_slot->Cast<LogicalFilter>();
	filter.expressions.clear();
	vector<unique_ptr<Expression>> asking;
	for (auto &expr : keep_exprs) {
		// the relational remainder stays here, below; a conjunct that draws stays where the query evaluates it
		if (AsksModel(*expr) && ReadsSeveralTables(*expr) && !AIExpressionHasVolatileNonAI(*expr)) {
			asking.push_back(std::move(expr));
		} else {
			filter.expressions.push_back(std::move(expr));
		}
	}
	if (filter.expressions.empty() && asking.empty()) {
		filter.expressions.push_back(std::move(node));
		filter.ResolveOperatorTypes();
		return;
	}
	// A filter never changes bindings, so the node's column references resolve through the lower
	// filter unchanged; the original projection map (child positions) moves up with the output.
	auto output_map = std::move(filter.projection_map);
	filter.projection_map.clear();
	if (filter.expressions.empty()) {
		// no relational remainder: the node takes its place
		filter.expressions.push_back(std::move(node));
		filter.ResolveOperatorTypes();
	} else {
		filter.ResolveOperatorTypes();
		auto ai_filter = make_uniq<LogicalFilter>();
		ai_filter->expressions.push_back(std::move(node));
		ai_filter->children.push_back(std::move(filter_slot));
		ai_filter->ResolveOperatorTypes();
		filter_slot = std::move(ai_filter);
	}
	if (!asking.empty()) {
		auto upper = make_uniq<LogicalFilter>();
		upper->expressions = std::move(asking);
		upper->children.push_back(std::move(filter_slot));
		upper->ResolveOperatorTypes();
		filter_slot = std::move(upper);
	}
	auto &top = filter_slot->Cast<LogicalFilter>();
	top.projection_map = std::move(output_map);
	top.ResolveOperatorTypes();
}

bool AIPredicateRewrite::RewriteMixedFilter(unique_ptr<LogicalOperator> &filter_slot) {
	auto &filter = filter_slot->Cast<LogicalFilter>();
	auto &context = optimizer.context;

	// Fire only for a boolean tree over >=2 AI leaves with >=1 non-ai_filter leaf. All-ai_filter falls
	// through to RewriteFilter's original (tested, unchanged) pure path.
	idx_t total = 0;
	bool any_non_filter = false;
	bool any_convertible = false;
	for (auto &expr : filter.expressions) {
		if (AIIsMixedBoolean(*expr)) {
			any_convertible = true;
			total += AICountMixedLeaves(*expr);
			if (AIAnyNonFilterLeaf(*expr)) {
				any_non_filter = true;
			}
		}
	}
	if (!any_convertible || total < 2 || !any_non_filter) {
		return false;
	}

	// One combined tree over the convertible predicates (ANDed) + leaves in tree order.
	vector<AIMixedLeaf> leaves;
	vector<unique_ptr<AIFilterTreeNode>> subtrees;
	for (auto &expr : filter.expressions) {
		if (AIIsMixedBoolean(*expr)) {
			subtrees.push_back(AIBuildMixedTree(*expr, leaves));
		}
	}
	unique_ptr<AIFilterTreeNode> tree = subtrees.size() == 1
	                                        ? std::move(subtrees[0])
	                                        : AIFilterTreeNode::Op(AIFilterTreeType::AND_OP, std::move(subtrees));
	const string tree_str = AIFilterTreeSerialize(*tree);
	const idx_t m = leaves.size();

	// Per leaf: the exact scalar-matching call prompt, the (feat_pred, feat_input) split, and the meta
	// token -- shared with the speculative pull-up via ai_filter_tree_build.
	vector<unique_ptr<Expression>> call_prompts, feat_pred, feat_input;
	string meta_str;
	if (!AIBuildMixedLeafArgs(context, leaves, call_prompts, feat_pred, feat_input, meta_str)) {
		return false; // a leaf was not bakeable -> leave the plan untouched
	}

	// Non-convertible predicates stay as separate filter expressions.
	vector<unique_ptr<Expression>> keep_exprs;
	for (auto &expr : filter.expressions) {
		if (!AIIsMixedBoolean(*expr)) {
			keep_exprs.push_back(std::move(expr));
		}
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
	auto node = BuildPredicateCall(std::move(args));
	if (!node) {
		return false; // bind failed: leave the plan untouched
	}

	InstallAINode(filter_slot, std::move(node), std::move(keep_exprs));
	return true;
}

void AIPredicateRewrite::RewriteFilter(unique_ptr<LogicalOperator> &filter_slot) {
	auto &filter = filter_slot->Cast<LogicalFilter>();

	// Mixed AI-comparison tree (>=2 leaves, >=1 non-ai_filter) -> generalized node; else fall through to
	// the pure-ai_filter path below.
	if (RewriteMixedFilter(filter_slot)) {
		return;
	}

	// A predicate is convertible when it is a pure ai_filter boolean tree. Only rewrite when there are
	// >=2 ai_filter leaves across the convertible predicates -- a lone ai_filter gains nothing.
	// A predicate whose prompt draws (nextval(), random()) is evaluated once per row as written; the node would
	// evaluate it again for its features (predicate/input split). It stays a separate filter expression, like a
	// relational one; the other AI predicates still fold.
	auto convertible = [](const Expression &expr) {
		return AIIsPureFilterBoolean(expr) && !AIExpressionHasVolatileNonAI(expr);
	};
	idx_t ai_leaf_count = 0;
	bool any_convertible = false;
	for (auto &expr : filter.expressions) {
		if (convertible(*expr)) {
			any_convertible = true;
			ai_leaf_count += AICountFilterLeaves(*expr);
		}
	}
	if (!any_convertible || ai_leaf_count < 2) {
		return;
	}

	// Build one combined tree (convertible predicates ANDed together) and copy the leaf prompts.
	vector<unique_ptr<Expression>> leaf_prompts;
	vector<unique_ptr<AIFilterTreeNode>> subtrees;
	for (auto &expr : filter.expressions) {
		if (convertible(*expr)) {
			subtrees.push_back(AIBuildFilterTree(*expr, leaf_prompts));
		}
	}
	unique_ptr<AIFilterTreeNode> tree = subtrees.size() == 1
	                                        ? std::move(subtrees[0])
	                                        : AIFilterTreeNode::Op(AIFilterTreeType::AND_OP, std::move(subtrees));
	const string tree_str = AIFilterTreeSerialize(*tree);
	const idx_t m = leaf_prompts.size();

	// Non-convertible predicates stay as separate filter expressions.
	vector<unique_ptr<Expression>> keep_exprs;
	for (auto &expr : filter.expressions) {
		if (!convertible(*expr)) {
			keep_exprs.push_back(std::move(expr));
		}
	}

	// Split each leaf's prompt into (predicate, input) text. The node embeds them internally (lazily,
	// overlapped with the LLM calls), so no projection or column remapping is needed -- the text
	// expressions reference the child's columns directly, right inside the filter.
	vector<unique_ptr<Expression>> pred_prompts(m), input_prompts(m);
	for (idx_t j = 0; j < m; j++) {
		auto split = AISplitPrompt(optimizer.context, *leaf_prompts[j]);
		pred_prompts[j] = std::move(split.first);
		input_prompts[j] = std::move(split.second);
	}

	// ai_function_with_embed(tree_str, prompt_0..{m-1}, pred_text_0..{m-1}, input_text_0..{m-1}) -- all
	// VARCHAR. The full prompt is what the LLM ai_filter sees; predicate/input are embedded inside the
	// node to build the MLP feature [pred_emb, input_emb, cos_sim].
	vector<unique_ptr<Expression>> pred_args;
	pred_args.reserve(1 + 3 * m);
	pred_args.push_back(make_uniq<BoundConstantExpression>(Value(tree_str)));
	for (idx_t j = 0; j < m; j++) {
		pred_args.push_back(std::move(leaf_prompts[j]));
	}
	for (idx_t j = 0; j < m; j++) {
		pred_args.push_back(std::move(pred_prompts[j]));
	}
	for (idx_t j = 0; j < m; j++) {
		pred_args.push_back(std::move(input_prompts[j]));
	}
	auto pred_expr = BuildPredicateCall(std::move(pred_args));
	if (!pred_expr) {
		return; // bind failed: leave the plan untouched
	}

	// The node goes above any non-convertible (relational) remainder, never beside it.
	InstallAINode(filter_slot, std::move(pred_expr), std::move(keep_exprs));
}

unique_ptr<Expression> AIPredicateRewrite::TryBuildReorderNode(const Expression &tree_expr) {
	// A single boolean expression that is an AI tree over >=2 leaves -> one ai_function_with_embed node.
	if (!AIIsMixedBoolean(tree_expr) || AICountMixedLeaves(tree_expr) < 2 || AIExpressionHasVolatileNonAI(tree_expr)) {
		return nullptr; // (volatile: see TryRewriteFilter)
	}
	vector<AIMixedLeaf> leaves;
	auto tree = AIBuildMixedTree(tree_expr, leaves);
	const string tree_str = AIFilterTreeSerialize(*tree);
	const idx_t m = leaves.size();

	vector<unique_ptr<Expression>> call_prompts, feat_pred, feat_input;
	string meta_str;
	if (!AIBuildMixedLeafArgs(optimizer.context, leaves, call_prompts, feat_pred, feat_input, meta_str)) {
		return nullptr; // a leaf was not bakeable
	}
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
	return BuildPredicateCall(std::move(args)); // null on bind failure -> caller leaves the tree untouched
}

void AIPredicateRewrite::RewriteCaseInExpression(unique_ptr<Expression> &expr) {
	if (expr->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
		auto &case_expr = expr->Cast<BoundCaseExpression>();
		for (auto &check : case_expr.CaseChecksMutable()) {
			// The WHEN condition is boolean; folding its AI tree into a node keeps it boolean, so the
			// node's per-row/cost-aware ordering + short-circuit replace DuckDB's adaptive-filter Select.
			if (auto node = TryBuildReorderNode(*check.when_expr)) {
				check.when_expr = std::move(node);
			} else {
				RewriteCaseInExpression(check.when_expr); // e.g. a nested CASE inside the condition
			}
			RewriteCaseInExpression(check.then_expr);
		}
		RewriteCaseInExpression(case_expr.ElseMutable());
		return;
	}
	ExpressionIterator::EnumerateChildren(*expr,
	                                      [&](unique_ptr<Expression> &child) { RewriteCaseInExpression(child); });
}

void AIPredicateRewrite::RewriteCaseInOperators(unique_ptr<LogicalOperator> &op) {
	for (auto &child : op->children) {
		RewriteCaseInOperators(child);
	}
	for (auto &expr : op->expressions) {
		RewriteCaseInExpression(expr);
	}
}

void AIPredicateRewrite::CollectFilters(unique_ptr<LogicalOperator> &op,
                                        vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> &out) {
	if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
		// Count AI leaves (ai_filter + ai_classify/ai_score/ai_complete comparisons); >=2 -> a reorder candidate.
		// The pull-up hands a join's condition back inside the filter as ONE conjunction: the AI predicate between
		// the two tables and whatever stood beside it in the join, a plain predicate included
		// (ai_filter(a.x, c.y) AND a.k + c.h > 2). Such a conjunction is no AI tree, so an AI predicate inside it is
		// HIDDEN: it was not counted, and the rewrite took the whole conjunction for part of the relational
		// remainder, which it leaves in a filter BELOW the node. Next to one more AI predicate the two were never
		// folded and each got a region of its own; next to two more, those two became the node and the hidden one
		// was asked first, for every row the plain predicate kept (a pair predicate, one on each table and a plain
		// one: 86 calls where the plan as written makes 30, and 6 once all three are one node;
		// test/sql/factor_join/calls_vs_plan_as_written.test). So the conjuncts of such a conjunction are counted
		// one by one, and where a hidden one brings the filter to two AI leaves or more, the filter is split into
		// its conjuncts: the rewrite then folds every AI one into the node and leaves the plain ones below it.
		idx_t ai_leaf_count = 0;
		idx_t hidden = 0;
		std::function<void(const Expression &, bool)> count_leaves = [&](const Expression &expr, bool inside) {
			if (AIIsMixedBoolean(expr)) {
				if (inside) {
					hidden += AICountMixedLeaves(expr);
				} else {
					ai_leaf_count += AICountMixedLeaves(expr);
				}
			} else if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
				ExpressionIterator::EnumerateChildren(expr,
				                                      [&](const Expression &child) { count_leaves(child, true); });
			}
		};
		for (auto &expr : op->expressions) {
			count_leaves(*expr, false);
		}
		if (hidden > 0 && ai_leaf_count + hidden >= 2) {
			LogicalFilter::SplitPredicates(op->expressions);
			ai_leaf_count += hidden;
		}
		if (ai_leaf_count >= 2) {
			out.push_back(op);
		}
	}
	for (auto &child : op->children) {
		CollectFilters(child, out);
	}
}

unique_ptr<LogicalOperator> AIPredicateRewrite::Optimize(unique_ptr<LogicalOperator> op) {
	if (!AIBoolSetting(optimizer.context, "ai_reorder", true)) {
		return op;
	}
	vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> filters;
	CollectFilters(op, filters);
	for (auto &filter_slot : filters) {
		RewriteFilter(filter_slot.get());
	}
	// Also fold AI boolean trees inside CASE WHEN conditions (anywhere: projection / aggregate / a CASE
	// used as a filter predicate). Runs after the filter rewrite so a filter already turned into a node is
	// simply skipped (it is not a CASE).
	RewriteCaseInOperators(op);
	return op;
}

} // namespace duckdb
