#include "optimizer/ai_region_rewrite.hpp"
#include "optimizer/semi_join_reducer.hpp"
#include "optimizer/ai_positional_maps.hpp"
#include "optimizer/ai_limit_pushdown.hpp" // AIOrderedLimitFilter
#include <unordered_set>
#include "duckdb/planner/operator/logical_order.hpp"

#include "ai_settings.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "filter_tree_order.hpp"
#include "optimizer/ai_filter_tree_build.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/bound_result_modifier.hpp" // BoundLimitNode / LimitNodeType
#include "plan/logical_ai_region.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <set>
#include <utility>

namespace duckdb {

//! A join shape whose output an AI filter should be buffered above. INNER/cross fan an input out into
//! DUPLICATES (dedup removes the repeated AI calls). A SEMI join does not fan out, but a Yannakakis semi-join
//! reducer feeds the AI filter its reduced rows in SMALL hash-join chunks (e.g. 3-4 rows) -- and the AI node
//! fires concurrently only WITHIN a chunk, so those become serial per-chunk waves. Wrapping above the SEMI
//! buffers the whole reduced set into ONE fully-concurrent batch. All are input-deterministic, so
//! dedup+broadcast stays result-identical.
static bool IsJoinCluster(const LogicalOperator &op, bool allow_fanout) {
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		const auto jt = op.Cast<LogicalComparisonJoin>().join_type;
		// SEMI does NOT fan out, so buffering above it is concurrency-only (no call-count change) -> always safe.
		if (jt == JoinType::SEMI || jt == JoinType::RIGHT_SEMI) {
			return true;
		}
		// INNER fans out into duplicates: deduping CHANGES the call count, so it is opt-in.
		return allow_fanout && jt == JoinType::INNER;
	}
	return allow_fanout && op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT;
}

static bool ContainsAnyAICall(const Expression &expr);

//! A filter that holds no function of ours: the relational remainder the reorder pass leaves below the node it
//! folds (`ai_filter(a.x, c.y) AND ai_filter(a.x) AND a.k + c.h > 2` above a join).
static bool IsPlainFilter(const LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_FILTER) {
		return false;
	}
	for (auto &expr : op.expressions) {
		if (ContainsAnyAICall(*expr)) {
			return false;
		}
	}
	return true;
}

// The dedup needs a fan-out below the AI call. That child may be the join cluster directly, or reached through
// a chain of row-preserving Projections above it -- the planner inserts a Projection between the pulled-up
// Filter and the join. Deduping above such projections stays result-preserving (they don't change which rows
// exist, only their columns), and the AI call's key columns are the projection's output that the dedup sees.
// A filter of plain predicates between the AI filter and the join does not hide the fan-out either: it drops rows
// of the join's output, and the ones it keeps are still the join's duplicates. Taken for a filter over a scan, the
// AI filter above it got a region only where no runtime join filter reaches the scans below, and none at all
// over an equi-join, so the node ran row by row over the join's fan-out.
static bool HasJoinClusterBelow(const LogicalOperator &op, bool allow_fanout) {
	if (IsJoinCluster(op, allow_fanout)) {
		return true;
	}
	return (op.type == LogicalOperatorType::LOGICAL_PROJECTION || IsPlainFilter(op)) && op.children.size() == 1 &&
	       HasJoinClusterBelow(*op.children[0], allow_fanout);
}

static bool IsDedupableAICall(const Expression &expr) {
	if (expr.GetExpressionType() != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	const auto name = expr.Cast<BoundFunctionExpression>().Function().GetName();
	// ai_function_with_embed: the combined reorder node in a Filter above the join. classify/score/prompt:
	// scalar AI calls in a Projection above the join. Plain ai_filter: a SINGLE ai_filter never forms a reorder
	// tree, so it stays scalar -- but it's still input-deterministic and its calls serialize per-chunk above a
	// join, so it benefits from the buffered concurrent batch too (AIDedupFireWaveScalar handles it). All are
	// input-deterministic, so dedup+broadcast is result-identical.
	return name == "ai_function_with_embed" || name == "ai_filter" || name == "ai_classify" || name == "ai_score" ||
	       name == "ai_complete";
}

static bool ContainsDedupableAICall(const Expression &expr) {
	if (IsDedupableAICall(expr)) {
		return true;
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && ContainsDedupableAICall(child)) {
			found = true;
		}
	});
	return found;
}

// Scan-level factorization (ai_factorize='all'): factorize AI calls over ANY child, not just join
// clusters -- a base table can hold many duplicate inputs, and even distinct inputs arrive fragmented
// into per-chunk batches that under-saturate LLM concurrency. 'filters' limits regions to join fan-outs.

// A scan targeted by a runtime DYNAMIC JOIN FILTER (JoinFilterPushdownOptimizer wires a hash join's build side
// to this Get). A region here would SINK the whole scan before the join build publishes that filter, evaluating
// the AI over every row the filter was about to prune (a 1-call plan becomes a full-table scan of LLM calls).
// Native lazy evaluation above the runtime-filtered scan is strictly better -> never factorize such a subtree.
static bool SubtreeHasDynamicFilterScan(const LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_GET && op.Cast<LogicalGet>().dynamic_filters) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeHasDynamicFilterScan(*child)) {
			return true;
		}
	}
	return false;
}

// `sole_predicate`: `expr` is the whole and only predicate of a FILTER. Only then may the region take the
// LIMIT's early-stop: it leaves every input after the k-th passer UNDECIDED, broadcast as false, which is
// only invisible when a filter directly above keeps exactly the decided passers. A node in a projection
// (`CASE WHEN ai_filter(a) OR ai_filter(b) THEN 1 ELSE 0 END ... LIMIT k`), inside a wrapper or beside
// another conjunct would emit those false verdicts as values, so it streams instead (the consumer's own
// early stop still ends the query after k rows and drops the queued calls).
bool AIRegionRewrite::HoistAICalls(unique_ptr<Expression> &expr, unique_ptr<LogicalOperator> &child_slot,
                                   int64_t limit_k, bool lazy_guard, bool sole_predicate, bool selects) {
	unique_ptr<Expression> unit; // what the region evaluates once per distinct input: `expr` itself, or a node
	bool hoist_expr = false;
	bool is_node = false;
	// Under a LIMIT only a NODE can stop early while deduping: its region counts the rows that pass and stops
	// at the k-th (AILeafRegionState::LimitByRow). A filter's sole predicate that can be a node of one leaf
	// becomes one here, so that a LIMIT over a single predicate is served like one over several; where it
	// cannot (or with ai_limit off) the scalar stays in place and streams to the limit, since a region that
	// deduped it without the limit would ask for rows the query never reads.
	const bool limit_leaf = limit_k >= 0 && sole_predicate && AIBoolSetting(optimizer.context, "ai_limit", true);
	if (IsDedupableAICall(*expr)) {
		const auto &name = expr->Cast<BoundFunctionExpression>().Function().GetName();
		is_node = name == "ai_function_with_embed" || name == "speculative_ai_function_with_embed";
		if (limit_k >= 0 && !is_node) {
			AIMixedLeaf leaf;
			if (limit_leaf && AIDetectMixedLeaf(*expr, leaf)) {
				vector<AIMixedLeaf> leaves {leaf};
				unit = AIBuildMixedNode(optimizer.context, *AIFilterTreeNode::Leaf(0), leaves);
			}
			if (!unit) {
				return false;
			}
			is_node = true;
		} else {
			hoist_expr = true;
		}
	} else if (!lazy_guard || limit_leaf) {
		// On the join path a wrapped predicate (`lower(ai_complete(x)) IN (...)`) is hoisted whole, as a
		// single-leaf node: the region answers the call once per distinct input and applies the wrapper, and
		// the join cluster below sees a node the factor graph can take. Not bakeable -> fall through and hoist
		// the call inside it. (On the scan path the call alone is hoisted, as for a bare scalar call: a lone
		// predicate has nothing to order, so the node's per-row features would be pure overhead. Under a LIMIT
		// the node is what makes the early stop possible, on either path and for any predicate of one call.)
		AIMixedLeaf leaf;
		if (AIDetectMixedLeaf(*expr, leaf) && (leaf.op == 'w' || limit_leaf)) {
			vector<AIMixedLeaf> leaves {leaf};
			unit = AIBuildMixedNode(optimizer.context, *AIFilterTreeNode::Leaf(0), leaves);
			is_node = unit != nullptr;
		} else if (limit_leaf && AIIsMixedBoolean(*expr) && AICountMixedLeaves(*expr) > 0) {
			// a boolean tree the fold left alone because it holds one call (`NOT ai_filter(x)`): the same node
			// AILimitPushdown would build inside the filter, built here so that the region serves it by row
			vector<AIMixedLeaf> leaves;
			const auto tree = AIBuildMixedTree(*expr, leaves);
			unit = AIBuildMixedNode(optimizer.context, *tree, leaves);
			is_node = unit != nullptr;
		}
	}
	if ((hoist_expr || unit) && AIExpressionHasVolatileNonAI(*expr)) {
		// a call whose prompt draws (nextval()/random()), or a wrapper that does: the region would evaluate it
		// once per distinct text, not once per row as the query says. The call stays native; a draw-free call
		// INSIDE it (ai_filter(ai_complete(x) || random())) is still hoisted below. A volatile term BESIDE the
		// call (ai_filter(x) OR random() < p) never reaches here: the check is on the unit, not the root.
		hoist_expr = false;
		unit.reset();
	}
	if (hoist_expr || unit) {
		const auto return_type = expr->GetReturnType();
		const auto dedup_index = optimizer.binder.GenerateTableIndex();
		auto dedup = make_uniq<LogicalAIRegion>(dedup_index, hoist_expr ? std::move(expr) : std::move(unit));
		dedup->limit =
		    is_node && sole_predicate ? limit_k : -1; // count-weighted early-stop: node AND sole filter predicate
		dedup->above_join = !lazy_guard; // the caller's scan path (no join below) is the one that sets lazy_guard
		dedup->children.push_back(std::move(child_slot));
		dedup->ResolveOperatorTypes();
		child_slot = std::move(dedup);
		expr = make_uniq<BoundColumnRefExpression>(return_type, ColumnBinding(dedup_index, ProjectionIndex(0)));
		return true;
	}
	// Call-safety: a hoisted region evaluates EVERY distinct input, so never hoist from a position native
	// execution evaluates lazily on a row subset -- factorization must never increase LLM calls. CASE, on both
	// paths: only the first WHEN condition runs on every row; later WHENs run on unmatched rows and THEN/ELSE on
	// their branch subsets, so a call hoisted from a branch would be asked for rows the branch never sees, and
	// the branch's other expressions would run there too (CAST(txt AS INTEGER) throws on a row the CASE skips).
	// Conjunctions, where they select rows (a filter's conjunct, a CASE's WHEN): the first operand of an AND or OR
	// runs on every row, each later one on the rows the earlier ones left undecided, so above a join only the
	// first operand's calls go to a region. (A call hoisted from a later operand was asked for every pair of
	// `a.k < c.k OR ai_filter(a.x, c.y)`, 400 calls where the plan as written asks about the 105 pairs the
	// comparison leaves open.) Where a conjunction is computed as a value (a SELECT list entry) every operand runs
	// on every row, and all their calls are hoisted. On the scan path none is: there the region has no fan-out to
	// fold, and the adaptive short-circuit may run any operand first.
	const auto cls = expr->GetExpressionClass();
	if (cls == ExpressionClass::BOUND_CONJUNCTION) {
		if (lazy_guard) {
			return false;
		}
		auto &operands = expr->Cast<BoundConjunctionExpression>().GetChildrenMutable();
		bool hoisted = false;
		for (idx_t i = 0; i < operands.size() && (i == 0 || !selects); i++) {
			if (HoistAICalls(operands[i], child_slot, limit_k, lazy_guard, false, selects)) {
				hoisted = true;
			}
		}
		return hoisted;
	}
	if (cls == ExpressionClass::BOUND_CASE) {
		auto &case_checks = expr->Cast<BoundCaseExpression>().CaseChecksMutable();
		if (case_checks.empty()) {
			return false;
		}
		return HoistAICalls(case_checks[0].when_expr, child_slot, limit_k, lazy_guard, false, true);
	}
	// COALESCE is lazy the same way: an argument is evaluated for the rows whose earlier arguments are all NULL,
	// so only the first one runs on every row. A call lifted out of a later argument was asked for the rows that
	// already had their value, and the cast inside its prompt raised an error on them: in a projection, and, since
	// the calls of an aggregate's arguments, GROUP BY keys and ORDER BY keys go to regions, there as well.
	if (cls == ExpressionClass::BOUND_OPERATOR && expr->GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
		auto &arguments = expr->Cast<BoundOperatorExpression>().GetChildrenMutable();
		return !arguments.empty() && HoistAICalls(arguments[0], child_slot, limit_k, lazy_guard, false);
	}
	bool hoisted = false;
	ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
		if (HoistAICalls(child, child_slot, limit_k, lazy_guard, false)) {
			hoisted = true;
		}
	});
	return hoisted;
}

//! Any function of ours in the expression: the calls a region can fold and the ones it leaves alone (ai_agg,
//! ai_embed, a speculative copy).
static bool ContainsAnyAICall(const Expression &expr) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		const auto &name = expr.Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName();
		if (StringUtil::StartsWith(name, "ai_") || StringUtil::StartsWith(name, "speculative_ai_")) {
			return true;
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && ContainsAnyAICall(child)) {
			found = true;
		}
	});
	return found;
}

//! The calls a region would fold in `expr`, by where they stand: `eager` where the plan as written evaluates them
//! for every row, `lazy` where it evaluates them for some rows only -- a later operand of an AND or OR that
//! selects rows, a CASE's later WHEN or one of its results, a later argument of COALESCE. (`in_lazy`: `expr`
//! itself stands there. `selects`: `expr` is evaluated as a selection, see HoistAICalls.)
static void CollectCallsByPosition(const Expression &expr, bool in_lazy, bool selects,
                                   vector<const Expression *> &eager, vector<const Expression *> &lazy) {
	if (IsDedupableAICall(expr)) {
		(in_lazy ? lazy : eager).push_back(&expr);
		return; // a call's own arguments are computed for every row it is asked for
	}
	const auto cls = expr.GetExpressionClass();
	if (cls == ExpressionClass::BOUND_CONJUNCTION) {
		// as a selection, each later operand runs on the rows the earlier ones left; as a value, all run on all
		auto &operands = expr.Cast<BoundConjunctionExpression>().GetChildren();
		for (idx_t i = 0; i < operands.size(); i++) {
			CollectCallsByPosition(*operands[i], in_lazy || (selects && i > 0), selects, eager, lazy);
		}
		return;
	}
	if (cls == ExpressionClass::BOUND_CASE) {
		auto &case_expr = expr.Cast<BoundCaseExpression>();
		auto &checks = case_expr.CaseChecks();
		for (idx_t i = 0; i < checks.size(); i++) {
			CollectCallsByPosition(*checks[i].when_expr, in_lazy || i > 0, true, eager, lazy);
			CollectCallsByPosition(*checks[i].then_expr, true, false, eager, lazy);
		}
		CollectCallsByPosition(case_expr.Else(), true, false, eager, lazy);
		return;
	}
	if (cls == ExpressionClass::BOUND_OPERATOR && expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
		auto &arguments = expr.Cast<BoundOperatorExpression>().GetChildren();
		for (idx_t i = 0; i < arguments.size(); i++) {
			CollectCallsByPosition(*arguments[i], in_lazy || i > 0, false, eager, lazy);
		}
		return;
	}
	ExpressionIterator::EnumerateChildren(
	    expr, [&](const Expression &child) { CollectCallsByPosition(child, in_lazy, false, eager, lazy); });
}

//! Does the filter conjunct `expr` ask the model for some of its rows only: a call at a lazy position that is not
//! asked for every row elsewhere in `expr` (lower(ai_complete(x)) IN ('yes', 'true') is an OR that holds the same
//! call twice, and its first operand asks it for every row)? HoistAICalls leaves such a call where it is.
static bool HoldsLazyAICall(const Expression &expr) {
	vector<const Expression *> eager, lazy;
	CollectCallsByPosition(expr, false, true, eager, lazy);
	for (auto *call : lazy) {
		bool asked_anyway = false;
		for (auto *other : eager) {
			asked_anyway = asked_anyway || Expression::Equals(*call, *other);
		}
		if (!asked_anyway) {
			return true;
		}
	}
	return false;
}

//! Does `expr` hold a call inside an AND or OR that the scan path leaves where it is (it hoists nothing out of a
//! conjunction): `ai_filter(a.x) OR a.k < 0`? Not an OR of comparisons of ONE call (lower(ai_complete(x)) IN
//! ('yes', 'true')): the query asks that call for every row, wherever it stands.
static bool HoldsCallInConjunction(const Expression &expr) {
	if (IsDedupableAICall(expr)) {
		return false;
	}
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
		vector<const Expression *> eager, lazy;
		CollectCallsByPosition(expr, false, true, eager, lazy);
		for (auto *call : lazy) {
			eager.push_back(call);
		}
		for (auto *call : eager) {
			if (!Expression::Equals(*call, *eager[0])) {
				return true; // two calls or more
			}
		}
		if (eager.empty()) {
			return false;
		}
		// one call: free of other row-varying input it is a predicate around that call, else a block
		bool reads_column = false;
		std::function<void(const Expression &)> walk = [&](const Expression &e) {
			if (IsDedupableAICall(e)) {
				return;
			}
			if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
				reads_column = true;
				return;
			}
			ExpressionIterator::EnumerateChildren(e, [&](const Expression &child) { walk(child); });
		};
		walk(expr);
		return reads_column;
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && HoldsCallInConjunction(child)) {
			found = true;
		}
	});
	return found;
}

//! A filter over a join whose conjuncts are part AI calls and part plain predicates that could not become join
//! conditions (`ai_filter(a.x || c.y) AND abs(a.d - c.d) <= 3`): the plain ones move into a filter of their own
//! below. The region built for the AI calls then folds only the rows they keep, so the model is never asked
//! about a pair a free predicate rejects (the row-by-row plan would not ask either: DuckDB runs the cheap
//! conjunct first). Only where a region is about to be built: a filter that holds no call a region folds (a
//! speculative copy beside a plain predicate) keeps its shape. The filter keeps its positional map; the new one
//! passes its input's columns on. With `unless_fallible` the filter also stays as written when a plain conjunct
//! can raise an error (`CAST(txt AS INTEGER) > 3`): below, it would be evaluated for the rows the AI predicates
//! reject, which the filter as written may never show it.
static void SplitPlainConjunctsBelow(LogicalOperator &filter, bool unless_fallible = false) {
	// Decide on the conjuncts as they are, an AND taken apart: a filter that keeps them all keeps its shape too.
	bool has_plain = false;
	bool has_ai = false;
	bool has_draw = false;
	bool has_fallible = false;
	std::function<void(const Expression &)> scan = [&](const Expression &expr) {
		if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
			ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) { scan(child); });
		} else if (ContainsDedupableAICall(expr)) {
			has_ai = true; // a call a region will fold: the reason to move the plain conjuncts out of its way
		} else if (!ContainsAnyAICall(expr)) {
			has_plain = true;
			has_draw = has_draw || expr.IsVolatile();
			has_fallible = has_fallible || AIExpressionCanThrowNonAI(expr, true);
		}
	};
	for (auto &expr : filter.expressions) {
		scan(*expr);
	}
	if (!has_plain || !has_ai || has_draw || (unless_fallible && has_fallible)) {
		return; // has_draw: where a draw runs decides how often it draws, so the filter stays as written
	}
	LogicalFilter::SplitPredicates(filter.expressions);
	auto lower = make_uniq<LogicalFilter>();
	for (idx_t i = 0; i < filter.expressions.size();) {
		if (ContainsAnyAICall(*filter.expressions[i])) {
			i++;
			continue;
		}
		lower->expressions.push_back(std::move(filter.expressions[i]));
		filter.expressions.erase(filter.expressions.begin() + NumericCast<int64_t>(i));
	}
	lower->children.push_back(std::move(filter.children[0]));
	lower->ResolveOperatorTypes();
	filter.children[0] = std::move(lower);
}

// A plain constant `LIMIT k` with offset 0 -> returns k; -1 otherwise. An ORDER BY ... LIMIT is a TOP_N (not
// a LOGICAL_LIMIT) and an ORDER_BY between the limit and the node breaks the projection-only descent, so this
// never fires for ordered limits: any k passers answer a plain LIMIT, an ordered one wants the first k in key
// order, and AILimitPushdown::TryOrderedLimit serves it where it can.
static int64_t GetConstantLimit(const LogicalOperator &op) {
	if (op.type != LogicalOperatorType::LOGICAL_LIMIT) {
		return -1;
	}
	auto &limit = op.Cast<LogicalLimit>();
	if (limit.limit_val.Type() != LimitNodeType::CONSTANT_VALUE) {
		return -1;
	}
	const bool offset_ok =
	    (limit.offset_val.Type() == LimitNodeType::CONSTANT_VALUE && limit.offset_val.GetConstantValue() == 0) ||
	    limit.offset_val.Type() == LimitNodeType::UNSET;
	return offset_ok ? static_cast<int64_t>(limit.limit_val.GetConstantValue()) : -1;
}

void AIRegionRewrite::Rewrite(unique_ptr<LogicalOperator> &op, int64_t limit_k) {
	// Propagate the enclosing constant LIMIT k down through the limit itself and row-preserving projections --
	// the same path AILimitPushdown descends. Any other operator (join, order-by, aggregate) breaks the gate.
	int64_t children_limit = -1;
	const int64_t here = GetConstantLimit(*op);
	if (here >= 0) {
		children_limit = here;
	} else if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
		children_limit = limit_k;
	}
	if (op->type == LogicalOperatorType::LOGICAL_TOP_N && AIBoolSetting(optimizer.context, "ai_limit", true)) {
		vector<unique_ptr<Expression>> keys;
		if (auto filter = AIOrderedLimitFilter(*op, keys)) {
			ordered_limit_filters.insert(filter.get());
		}
	}
	for (auto &child : op->children) {
		Rewrite(child, children_limit);
	}
	// taken out of the set here, so that the address can never match another operator later in the pass
	const bool under_ordered_limit = ordered_limit_filters.erase(op.get()) > 0;
	// A Filter or Projection whose single child is a join cluster: hoist every AI scalar call it contains --
	// top-level (ai_function_with_embed in a Filter; ai_classify/ai_score/ai_complete in a Projection) OR
	// nested inside a predicate (the ai_classify(x) inside `ai_classify(x)='a'`) -- into LogicalAIRegion ops
	// stacked below, so each runs once per distinct input over the whole join output. The predicate / select
	// list then references the deduplicated result column. (Reorder stays ai_filter-specific; this is the
	// operator handling AI functions in a WHERE / SELECT above a join.)
	// An AGGREGATE holds AI calls of its own: a GROUP BY key (GROUP BY ai_classify(x)), an aggregate's argument
	// (sum(ai_score(x)), sum(CASE WHEN ai_filter(x) ...)) or its FILTER clause. The planner keeps them inside the
	// operator; only its physical plan makes the projection that computes them, for every input row, after this
	// pass. So they are hoisted here like a projection's calls -- the same expressions, evaluated on the same rows.
	const bool is_filter = op->type == LogicalOperatorType::LOGICAL_FILTER;
	const bool is_projection = op->type == LogicalOperatorType::LOGICAL_PROJECTION;
	const bool is_aggregate = op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
	if ((!is_filter && !is_projection && !is_aggregate) || op->children.size() != 1) {
		return;
	}
	const bool above_join = HasJoinClusterBelow(*op->children[0], allow_fanout_dedup);
	bool lazy_guard = false;
	if (above_join && is_filter && allow_fanout_dedup) {
		SplitPlainConjunctsBelow(*op);
	}
	if (!above_join) {
		// STAGE 3 (scan-level factorization): the same fold -> evaluate-per-rep -> fan-out applies over ANY
		// child. A base table can hold many duplicate inputs (the fold collapses them globally, across chunks,
		// where the scalar path only dedups within one 2048-row chunk), and the region batches distinct reps to
		// the cardinality floor so LLM concurrency saturates instead of firing per-chunk waves. Guards keep it
		// call-safe: (a) a FILTER is factorized only when EVERY conjunct carries a dedupable AI call -- a mixed
		// relational+AI filter keeps native adaptive short-circuit order (base-column predicates were already
		// pushed into the scan; hoisting the AI part would evaluate rows a remaining relational conjunct
		// discards); (b) lazily-evaluated positions never hoist (lazy_guard in HoistAICalls); (c) under a constant
		// LIMIT a scalar call is hoisted only where its region can take the LIMIT (the filter's sole predicate,
		// as a node of one leaf); elsewhere it stays in place and streams to the limit's early stop.
		if (!allow_fanout_dedup || !scan_regions) {
			return;
		}
		if (SubtreeHasDynamicFilterScan(*op->children[0])) {
			return; // a runtime join filter will prune this input at execution; folding it eagerly wastes calls
		}
		if (is_filter && under_ordered_limit) {
			// under ORDER BY <plain keys> LIMIT k the rows are worth sorting before they are asked about, which
			// takes a region for the AI predicates (AILimitPushdown::TryOrderedLimit); the plain conjuncts go into
			// a filter of their own below it, as above a join, so that rule (a) no longer keeps the filter native.
			// Not one that can raise an error: the filter then stays as written, and so does the plan
			SplitPlainConjunctsBelow(*op, true);
		}
		if (is_filter) {
			for (auto &expr : op->expressions) {
				if (!ContainsDedupableAICall(*expr)) {
					return;
				}
				// (d) nor is a filter one of whose conjuncts keeps a call of its own in place: one that asks the
				// model for some rows only (`a.k < 30 OR ai_filter(a.x)`), or that ties the call to a column in
				// an AND or OR (`ai_filter(a.x) OR a.k < 0`). A region for another conjunct's call would ask it
				// for every row, the ones that conjunct was written to remove first among them (68 calls where
				// the plan as written makes 27)
				if (HoldsLazyAICall(*expr) || HoldsCallInConjunction(*expr)) {
					return;
				}
			}
		}
		lazy_guard = true;
	}
	// Under a constant LIMIT k, push k INTO the dedup so it stops the distinct-input evaluation once the first k
	// rows that pass are known -- this is the one shape where dedup and LIMIT COMPOSE: the dedup already keeps
	// the rows of each input for its broadcast. HoistAICalls does this for an ai_function_with_embed node (the
	// region that counts passers evaluates nodes), and turns a filter's sole scalar predicate into a node of one
	// leaf for it; any other scalar AI call is left in place to stream to the limit's natural early stop (a
	// blocking scalar dedup would defeat it).
	bool changed = false;
	const bool sole_predicate = is_filter && op->expressions.size() == 1;
	// an aggregate reads its whole input whatever LIMIT sits above it: no early stop reaches below it
	const int64_t hoist_limit = is_aggregate ? -1 : limit_k;
	if (is_filter && above_join) {
		// The conjuncts the planner can order go first: a node, a call that is a conjunct of its own, a leaf around
		// one call (ai_classify(x) = 'a'). A conjunct that only holds a call (`ai_filter(a.x, c.y) OR a.k < c.k`,
		// `ai_complete(a.x) = c.name`) is no leaf of any node, so nothing orders it against the others: its
		// region asks for every row of its input. Where both kinds stand in one filter, the first kind's results
		// are tested in a filter of their own below, and the second kind's regions fold the rows that filter
		// keeps -- as the plan as written asks the join's condition for the pairs of the rows its tables' own
		// predicates kept (a predicate on b that fails every row: 1 call as written, 15 with the pair's region
		// asked first).
		vector<idx_t> ordered;
		bool unordered_left = false;
		for (idx_t i = 0; i < op->expressions.size(); i++) {
			auto &expr = op->expressions[i];
			AIMixedLeaf leaf;
			if (IsDedupableAICall(*expr) || AIDetectMixedLeaf(*expr, leaf)) {
				if (HoistAICalls(expr, op->children[0], hoist_limit, lazy_guard, sole_predicate, true)) {
					changed = true;
					if (!ContainsDedupableAICall(*expr)) {
						ordered.push_back(i);
					}
				}
			} else if (ContainsDedupableAICall(*expr)) {
				unordered_left = true;
			}
		}
		// Not where a conjunct that would then be tested after the others can raise an error (a cast that parses,
		// a division): it is evaluated for the rows the others reject too, as it was before, so whether the query
		// fails does not turn on what the model answers to another predicate
		bool can_fail = false;
		for (idx_t i = 0; i < op->expressions.size() && unordered_left; i++) {
			if (std::find(ordered.begin(), ordered.end(), i) == ordered.end() &&
			    AIExpressionCanThrowNonAI(*op->expressions[i])) {
				can_fail = true;
			}
		}
		if (unordered_left && !ordered.empty() && !can_fail) {
			auto lower = make_uniq<LogicalFilter>();
			for (idx_t n = ordered.size(); n-- > 0;) {
				const auto at = op->expressions.begin() + NumericCast<int64_t>(ordered[n]);
				lower->expressions.insert(lower->expressions.begin(), std::move(*at));
				op->expressions.erase(at);
			}
			lower->children.push_back(std::move(op->children[0]));
			lower->ResolveOperatorTypes();
			op->children[0] = std::move(lower);
		}
	}
	for (auto &expr : op->expressions) {
		if (HoistAICalls(expr, op->children[0], hoist_limit, lazy_guard, sole_predicate, is_filter)) {
			changed = true;
		}
	}
	if (is_aggregate) {
		for (auto &group : op->Cast<LogicalAggregate>().groups) {
			if (HoistAICalls(group, op->children[0], -1, lazy_guard, false)) {
				changed = true;
			}
		}
	}
	if (changed) {
		op->ResolveOperatorTypes();
	}
}

unique_ptr<LogicalOperator> AIRegionRewrite::Optimize(unique_ptr<LogicalOperator> op) {
	// SCALAR AI fan-out dedup is ON BY DEFAULT (opt OUT with DUCKDB_AI_DEDUP=off/0). A join fan-out repeats
	// each input row; re-evaluating an ai_filter/classify/score/complete on the same input is pure wasted LLM
	// cost, and the answer depends only on the columns the call reads -> dedup+broadcast is result-preserving.
	// (Blocking, but the LIMIT deferral protects early-stop and a large buffer spills to disk.) The SEMI-reducer
	// buffering runs regardless (concurrency-only). ai_agg is EXCLUDED -- see below.
	const string mode = AIVarcharSetting(optimizer.context, "ai_factorize", "all");
	allow_fanout_dedup = mode != "off";
	scan_regions = mode == "all";
	// Inserting a region under one side of a join APPENDS its result column to that side's output, shifting
	// later positions in ancestors' positional maps (filters, orders and joins): remap them by identity.
	const PositionalMapSnapshot maps(*op);
	Rewrite(op, -1);
	maps.Remap(*op);
	return op;
}

} // namespace duckdb
