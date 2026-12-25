#include "optimizer/semi_join_reducer.hpp"
#include <functional>
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "plan/logical_ai_region.hpp"

#include "ai_client.hpp"
#include "ai_settings.hpp"

#include <algorithm>

#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_sample.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/function/scalar/regexp.hpp"
#include "duckdb/planner/logical_operator_deep_copy.hpp"
#include "duckdb/common/enums/join_type.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

namespace duckdb {

static bool ExpressionHasAIFunction(const Expression &expr) {
	if (expr.GetExpressionType() == ExpressionType::BOUND_FUNCTION) {
		auto &fname = expr.Cast<BoundFunctionExpression>().Function().GetName();
		if (fname == "ai_filter" || fname == "ai_classify" || fname == "ai_score" || fname == "ai_complete") {
			return true;
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && ExpressionHasAIFunction(child)) {
			found = true;
		}
	});
	return found;
}

// A leaf is "selective" if its subtree carries a relational selection -- a Filter node or a table-scan with
// pushed-down filters. Semi-joining an AI table by such a neighbor shrinks the AI table (few distinct join
// keys survive), so it's worth reducing the AI table by it even when the neighbor has more rows.
static bool SubtreeHasSelection(const LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
		return true;
	}
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		for (auto &tf : op.Cast<LogicalGet>().table_filters) {
			(void)tf;
			return true; // a pushed-down table filter -> selective
		}
	}
	for (auto &child : op.children) {
		if (SubtreeHasSelection(*child)) {
			return true;
		}
	}
	return false;
}

bool SemiJoinReducer::OperatorHasAIFunction(const LogicalOperator &op) {
	for (auto &expr : op.expressions) {
		if (ExpressionHasAIFunction(*expr)) {
			return true;
		}
	}
	// Filter pushdown folds an above-join AI predicate into the join as a condition, so look there too.
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		for (auto &cond : op.Cast<LogicalComparisonJoin>().conditions) {
			if (cond.IsComparison()) {
				if (ExpressionHasAIFunction(cond.GetLHS()) || ExpressionHasAIFunction(cond.GetRHS())) {
					return true;
				}
			} else if (ExpressionHasAIFunction(cond.GetJoinExpression())) {
				return true;
			}
		}
	}
	return false;
}

bool SemiJoinReducer::SubtreeHasAIFunction(const LogicalOperator &op) {
	if (OperatorHasAIFunction(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeHasAIFunction(*child)) {
			return true;
		}
	}
	return false;
}

bool SemiJoinReducer::ClusterHasAIFunction(const LogicalOperator &op) const {
	if (OperatorHasAIFunction(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (IsClusterNode(*child)) {
			// descend through the cluster's own inner-join / cross-product nodes
			if (ClusterHasAIFunction(*child)) {
				return true;
			}
		} else if (check_leaves && SubtreeHasAIFunction(*child)) {
			// an ai_filter pushed down into this leaf still feeds off the joins
			return true;
		}
	}
	return false;
}

bool SemiJoinReducer::IsClusterNode(const LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		return op.Cast<LogicalComparisonJoin>().join_type == JoinType::INNER;
	}
	return op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT;
}

void SemiJoinReducer::GatherCluster(unique_ptr<LogicalOperator> &op,
                                    vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> &leaves,
                                    vector<Edge> &edges) {
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		auto &join = op->Cast<LogicalComparisonJoin>();
		for (auto &cond : join.conditions) {
			// Non-comparison conditions (e.g. an ai_filter predicate folded into the join) carry no
			// equi-join edge; skip them. Calling GetComparisonType() on them would throw.
			if (!cond.IsComparison() || cond.GetComparisonType() != ExpressionType::COMPARE_EQUAL) {
				continue;
			}
			auto &lhs = cond.GetLHS();
			auto &rhs = cond.GetRHS();
			// A side is a column, possibly under the CASTs the binder adds to coerce the two key types.
			auto key_column = [](const Expression &side) -> const BoundColumnRefExpression * {
				const Expression *e = &side;
				while (BoundCastExpression::IsCast(*e)) {
					e = &BoundCastExpression::Child(e->Cast<BoundFunctionExpression>());
				}
				return e->GetExpressionType() == ExpressionType::BOUND_COLUMN_REF ? &e->Cast<BoundColumnRefExpression>()
				                                                                  : nullptr;
			};
			// Or a COMPUTED key ('bookid_' || REPLACE(purchase_id, ...)): an expression over one relation's columns
			// that can't throw, isn't volatile and calls no AI function. The SEMI evaluates it on rows the original
			// join may never see (the reducer copy keeps only its relational skeleton), so it must be safe on any row.
			auto key_expression = [](const Expression &side) -> const BoundColumnRefExpression * {
				if (side.IsVolatile() || side.CanThrow() || ExpressionHasAIFunction(side)) {
					return nullptr;
				}
				const BoundColumnRefExpression *first = nullptr;
				bool ok = true;
				std::function<void(const Expression &)> walk = [&](const Expression &e) {
					if (e.GetExpressionClass() == ExpressionClass::BOUND_SUBQUERY) {
						ok = false;
						return;
					}
					if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
						auto &colref = e.Cast<BoundColumnRefExpression>();
						if (colref.Depth() != 0 ||
						    (first && colref.Binding().table_index != first->Binding().table_index)) {
							ok = false;
						} else if (!first) {
							first = &colref;
						}
						return;
					}
					ExpressionIterator::EnumerateChildren(e, [&](const Expression &child) { walk(child); });
				};
				walk(side);
				return ok ? first : nullptr;
			};
			const auto *lref = key_column(lhs);
			const auto *rref = key_column(rhs);
			if (!lref) {
				lref = key_expression(lhs);
			}
			if (!rref) {
				rref = key_expression(rhs);
			}
			if (!lref || !rref) {
				continue;
			}
			Edge edge {lref->Binding(), lref->GetReturnType(), rref->Binding(), rref->GetReturnType(), nullptr,
			           nullptr};
			if (&lhs != lref) {
				edge.left_expr = shared_ptr<Expression>(lhs.Copy().release());
			}
			if (&rhs != rref) {
				edge.right_expr = shared_ptr<Expression>(rhs.Copy().release());
			}
			edges.push_back(std::move(edge));
		}
	}
	for (auto &child : op->children) {
		GatherChild(child, leaves, edges);
	}
}

//! Classify one child of a cluster: recurse into nested clusters, look PAST a materialised-CTE
//! node into its main query, otherwise take it as a leaf.
//! A materialised CTE is an optimisation barrier: treating the node as an opaque leaf hides the
//! whole join tree beneath it, so no reduction reaches the relations inside and a semantic filter
//! down there runs on its full base table. Only the MAIN QUERY (children[1]) is entered; the CTE
//! BODY (children[0]) is a separate scope that other references also read, so pruning it by this
//! query's keys would be wrong.
void SemiJoinReducer::GatherChild(unique_ptr<LogicalOperator> &child,
                                  vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> &leaves,
                                  vector<Edge> &edges) {
	if (IsClusterNode(*child)) {
		GatherCluster(child, leaves, edges);
		return;
	}
	if (child->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE && child->children.size() > 1) {
		scope_stack.push_back(child->Cast<LogicalMaterializedCTE>().table_index.index);
		GatherChild(child->children[1], leaves, edges);
		scope_stack.pop_back();
		return;
	}
	leaves.push_back(std::ref(child));
	leaf_scopes.push_back(scope_stack);
}

//! Strip AI predicates from a COPIED reducer subtree, leaving its relational skeleton.
//! A SEMI join reduces by the KEYS the build side produces, so dropping the build copy's AI
//! predicates yields a SUPERSET of that relation's real rows -- the reduction then prunes only
//! tuples that could not join even against the unfiltered neighbour, which is still
//! result-preserving. It just prunes a little less than the full neighbour would.
//! This is what makes reducing BY an AI-bearing neighbour safe: no LLM predicate is duplicated,
//! so there is no extra cost, no verdict-consistency question, and no AI expression in the copy
//! to re-bind. Returns false if an AI call sits somewhere we cannot strip (a join condition or a
//! projection), in which case the caller skips this reduction.
//! Whether MORE rows out of `op`'s child `c` can only mean more (never fewer) rows out of `op`: the
//! position is monotone, so an AI predicate stripped beneath it keeps the copy a superset. It is not for
//! the excluded side of an ANTI join, a MARK's or SINGLE's subquery side, the null-extended side of an
//! outer join (a filter above may test IS NULL), EXCEPT's right side, a CTE body (its references may sit
//! anywhere), or anything whose output depends on the row set as a whole: a LIMIT / TOP_N / SAMPLE, a
//! window, an aggregate (HAVING, or a key computed by it), DISTINCT ON, a recursive CTE.
//! The one table of which child a one-sided join keeps every row of (LEFT, SINGLE, ANTI, MARK and SEMI the left,
//! RIGHT, RIGHT_ANTI and RIGHT_SEMI the right): the stripping superset rule and the reducer's descent read it.
static bool JoinPreservesChild(JoinType type, idx_t child) {
	switch (type) {
	case JoinType::LEFT:
	case JoinType::SINGLE:
	case JoinType::ANTI:
	case JoinType::MARK:
	case JoinType::SEMI:
		return child == 0;
	case JoinType::RIGHT:
	case JoinType::RIGHT_ANTI:
	case JoinType::RIGHT_SEMI:
		return child == 1;
	default:
		return false;
	}
}

static bool StripKeepsSuperset(const LogicalOperator &op, idx_t child) {
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
		// The right side supplies the CLOSEST match: more right rows can replace a match rather than add
		// one, so its keys are not a superset. More left rows only add output rows.
		return child == 0 && (op.Cast<LogicalJoin>().join_type == JoinType::INNER ||
		                      op.Cast<LogicalJoin>().join_type == JoinType::LEFT);
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		switch (op.Cast<LogicalJoin>().join_type) {
		case JoinType::INNER:
		case JoinType::SEMI:
		case JoinType::RIGHT_SEMI:
			return true;
		case JoinType::LEFT:
		case JoinType::SINGLE:
		case JoinType::ANTI:
		case JoinType::MARK:
		case JoinType::RIGHT:
		case JoinType::RIGHT_ANTI:
			return JoinPreservesChild(op.Cast<LogicalJoin>().join_type, child);
		default:
			return false; // FULL OUTER, anything new
		}
	case LogicalOperatorType::LOGICAL_EXCEPT:
	case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		return child == (op.type == LogicalOperatorType::LOGICAL_EXCEPT ? 0 : 1);
	case LogicalOperatorType::LOGICAL_PROJECTION:
	case LogicalOperatorType::LOGICAL_FILTER:
	case LogicalOperatorType::LOGICAL_ORDER_BY:
	case LogicalOperatorType::LOGICAL_UNION:
	case LogicalOperatorType::LOGICAL_INTERSECT:
	case LogicalOperatorType::LOGICAL_UNNEST:
	case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		return true;
	case LogicalOperatorType::LOGICAL_DISTINCT:
		return op.Cast<LogicalDistinct>().distinct_type == DistinctType::DISTINCT;
	default:
		return false;
	}
}

static bool StripAIPredicatesBelow(unique_ptr<LogicalOperator> &op, bool monotone) {
	for (idx_t c = 0; c < op->children.size(); c++) {
		if (!StripAIPredicatesBelow(op->children[c], monotone && StripKeepsSuperset(*op, c))) {
			return false;
		}
	}
	if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
		auto &filter = op->Cast<LogicalFilter>();
		vector<unique_ptr<Expression>> keep;
		for (auto &expr : filter.expressions) {
			if (!ExpressionHasAIFunction(*expr)) {
				keep.push_back(std::move(expr));
			} else if (!monotone) {
				// Stripping here could SHRINK the copy (more rows into an anti join's excluded side, a
				// LIMIT, a HAVING ...): the reduction would drop rows that join. Skip this reducer instead.
				return false;
			}
		}
		if (keep.empty()) {
			// Purely semantic filter: neutralise it to TRUE rather than splicing the node out.
			// Removing the node would drop its projection_map and change the copy's output
			// bindings, which makes the caller's binding check fail and silently skips the
			// reduction (observed as spliced=0 on three of Q22's six reductions).
			keep.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)));
		}
		filter.expressions = std::move(keep);
		return true;
	}
	// An INNER join on an arbitrary condition (the planner folds `FROM a, c WHERE ai_filter(a.x, c.y)` into one:
	// the AI predicate IS the join's condition, and it is held in a member of its own, not among the operator's
	// expressions). Its AI conjuncts go like a filter's: without them the join keeps every pair they would have
	// kept and more, so the copy stays a superset. Overlooked, the copy kept the predicate, and a neighbour was
	// reduced by a join that asked the model about every pair on its own account: calls the real join never
	// needs where another predicate empties it first (126 where the plan as written makes 6;
	// test/sql/factor_join/calls_vs_plan_as_written.test).
	if (op->type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
		auto &join = op->Cast<LogicalAnyJoin>();
		if (join.condition && ExpressionHasAIFunction(*join.condition)) {
			if (!monotone || join.join_type != JoinType::INNER) {
				return false; // an outer or anti join's condition decides which rows are padded or excluded
			}
			vector<unique_ptr<Expression>> conjuncts;
			conjuncts.push_back(std::move(join.condition));
			LogicalFilter::SplitPredicates(conjuncts);
			unique_ptr<Expression> kept;
			for (auto &conjunct : conjuncts) {
				if (ExpressionHasAIFunction(*conjunct)) {
					continue;
				}
				kept = kept ? make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(kept),
				                                                    std::move(conjunct))
				            : std::move(conjunct);
			}
			join.condition = kept ? std::move(kept) : make_uniq<BoundConstantExpression>(Value::BOOLEAN(true));
		}
		return true;
	}
	// any AI call left outside a filter (join condition, projection) is not strippable
	bool has_ai = false;
	for (auto &expr : op->expressions) {
		if (ExpressionHasAIFunction(*expr)) {
			has_ai = true;
		}
	}
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		for (auto &cond : op->Cast<LogicalComparisonJoin>().conditions) {
			if (!cond.IsComparison() && ExpressionHasAIFunction(cond.GetJoinExpression())) {
				has_ai = true;
			}
		}
	}
	return !has_ai;
}

bool AIStripAIPredicates(unique_ptr<LogicalOperator> &op) {
	return StripAIPredicatesBelow(op, true);
}

bool AIExpressionHasVolatileNonAI(const Expression &expr) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		auto &fn = expr.Cast<BoundFunctionExpression>();
		const string &name = fn.Function().GetName().GetIdentifierName();
		const bool is_ai = StringUtil::StartsWith(name, "ai_") || name == "speculative_ai_function_with_embed";
		const bool takes_lambda = fn.Function().HasBindLambdaCallback();
		if (!is_ai && !takes_lambda && fn.Function().GetStability() == FunctionStability::VOLATILE) {
			return true;
		}
		// A lambda function takes its body's volatility (list_transform(l, x -> x + random()) binds VOLATILE), and
		// the body is not among the expression's children. An AI call inside it (x -> ai_complete(x)) is as exempt
		// as one outside, so the body gets this same walk instead of the function's stability.
		if (takes_lambda && fn.BindInfo()) {
			auto body = fn.BindInfo()->Cast<LambdaFunctionData>().GetLambdaExpression();
			if (body && AIExpressionHasVolatileNonAI(*body)) {
				return true;
			}
		}
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && AIExpressionHasVolatileNonAI(child)) {
			found = true;
		}
	});
	return found;
}

bool AIOperatorHasVolatileNonAI(const LogicalOperator &op) {
	// a SAMPLE draws its rows: a copy draws other rows, unless the query asked for a sample that repeats
	// (REPEATABLE (seed)). DuckDB moves a SYSTEM sample of a base table into the scan itself, so the scan is
	// asked too: TABLESAMPLE SYSTEM (50%) of a four-row table is the table or nothing, and a copy that draws on
	// its own agrees with the scan half of the time
	if (op.type == LogicalOperatorType::LOGICAL_SAMPLE) {
		auto &options = op.Cast<LogicalSample>().sample_options;
		if (!options || !options->repeatable) {
			return true;
		}
	}
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		auto &options = op.Cast<LogicalGet>().extra_info.sample_options;
		if (options && !options->repeatable) {
			return true;
		}
	}
	// every slot an operator keeps an expression in: `expressions`, an aggregate's groups, a sort's or
	// top-N's orders, a join's conditions (comparison, ASOF, delim, any-join), a limit's bounds
	bool found = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](const unique_ptr<Expression> *e) {
		if (!found && *e && AIExpressionHasVolatileNonAI(**e)) {
			found = true;
		}
	});
	return found;
}

// A cast that parses: its source is text (VARCHAR, BLOB, BIT), so whether it fails depends on the row's bytes.
// Casts between numeric or temporal types are typed as throwable too (BIGINT -> TINYINT can overflow), but the
// ones a plan carries are almost all DuckDB's own compressed-materialization and statistics narrowings, which
// cannot fail by construction; gating on them would pin nearly every lift and reduction (agent_bench +840 calls).
static bool IsIntegralType(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
	case LogicalTypeId::UBIGINT:
		return true;
	default:
		return false;
	}
}

// A cast whose failure depends on the row: a parse from text, a float/decimal/huge value into a narrower type,
// anything but an integer-to-integer narrowing. Those narrowings are where DuckDB's own type pushdown puts the
// casts it has proven safe (CAST(#0 AS TINYINT) over a range(1, 11) column); a user's CAST(x AS TINYINT) that
// overflows on a row the AI predicate would have rejected is the accepted residual risk.
static bool IsDataDependentCast(const BoundFunctionExpression &fn) {
	const auto source = BoundCastExpression::SourceType(fn);
	const auto &target = BoundCastExpression::TargetType(fn);
	if (!BoundCastExpression::CastCanThrow(source, target, BoundCastExpression::IsTryCast(fn))) {
		return false;
	}
	return !(IsIntegralType(source) && IsIntegralType(target));
}

//! FLOAT or DOUBLE anywhere in `type`: a bare column, a list or array element, a struct field, a map side, a union
//! member. Equality on such values is not identity (-0.0 = 0.0, NaN = NaN), so f(a) may differ from f(b).
static bool TypeContainsApproximate(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
		return true;
	case LogicalTypeId::LIST:
		return TypeContainsApproximate(ListType::GetChildType(type));
	case LogicalTypeId::ARRAY:
		return TypeContainsApproximate(ArrayType::GetChildType(type));
	case LogicalTypeId::MAP:
		return TypeContainsApproximate(MapType::KeyType(type)) || TypeContainsApproximate(MapType::ValueType(type));
	case LogicalTypeId::STRUCT:
	case LogicalTypeId::UNION:
		for (auto &child : StructType::GetChildTypes(type)) {
			if (TypeContainsApproximate(child.second)) {
				return true;
			}
		}
		return false;
	default:
		return false;
	}
}

static bool IsAIFunctionName(const string &name) {
	return StringUtil::StartsWith(name, "ai_") || name == "speculative_ai_function_with_embed";
}

// +, - and * are declared fallible for one reason, integer overflow; a key or a prompt-building projection that
// adds, subtracts or multiplies (rid * 2 AS rkey, price + 1) is treated as safe to evaluate on more rows than
// the query does. The residual risk is an overflow on a row the AI predicate would have rejected, which the
// query would not have hit; it is accepted so that the common computed key keeps its reduction.
static bool IsOverflowOnlyArithmetic(const BoundFunctionExpression &fn) {
	const string &name = fn.Function().GetName().GetIdentifierName();
	return name == "+" || name == "-" || name == "*";
}

// A regular-expression call whose pattern is a constant cannot throw on a data row: the pattern is compiled once
// (DuckDB's RegexExtractBind already clears the function's error mode in that case, RegexReplaceBind does not),
// and a constant replacement string is validated here the way RE2 validates it per call. A non-constant
// pattern or replacement, a non-constant options string, or the byte escape \C (a partial character in the
// result) keep the function fallible.
static bool IsConstantPatternRegex(const BoundFunctionExpression &fn) {
	const string &name = fn.Function().GetName().GetIdentifierName();
	const bool is_replace = name == "regexp_replace";
	if (name != "regexp_matches" && name != "regexp_full_match" && name != "regexp_extract" &&
	    name != "regexp_extract_all" && name != "regexp_split_to_array" && !is_replace) {
		return false;
	}
	const idx_t options_idx = is_replace ? 3 : 2;
	if (fn.GetChildren().size() < 2 || fn.GetChildren().size() <= options_idx - 1) {
		return false;
	}
	auto constant_string = [&](idx_t i, string &out) {
		if (i >= fn.GetChildren().size()) {
			out.clear();
			return true; // absent: the default
		}
		if (fn.GetChildren()[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
			return false;
		}
		auto &value = fn.GetChildren()[i]->Cast<BoundConstantExpression>().GetValue();
		if (value.IsNull() || value.type().id() != LogicalTypeId::VARCHAR) {
			return false;
		}
		out = StringValue::Get(value);
		return true;
	};
	string pattern, replacement, options_str;
	if (!constant_string(1, pattern) || pattern.find("\\C") != string::npos) {
		return false;
	}
	if (is_replace && !constant_string(2, replacement)) {
		return false;
	}
	if (name == "regexp_extract" || name == "regexp_extract_all") {
		// the group argument is an integer or a constant list; the options string sits one further
		if (fn.GetChildren().size() > 2 &&
		    fn.GetChildren()[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
			return false;
		}
		if (!constant_string(3, options_str)) {
			return false;
		}
	} else if (!constant_string(options_idx, options_str)) {
		return false;
	}
	duckdb_re2::RE2::Options options;
	options.set_log_errors(false);
	bool global_replace = false; // 'g' is valid for regexp_replace only; the parser throws on it otherwise
	try {
		regexp_util::ParseRegexOptions(options_str, options, is_replace ? &global_replace : nullptr);
	} catch (...) {
		return false;
	}
	duckdb_re2::RE2 re(pattern, options);
	if (!re.ok()) {
		return false;
	}
	if (is_replace) {
		string error;
		if (!re.CheckRewriteString(replacement, &error)) {
			return false;
		}
	}
	return true;
}

// A division or a modulo fails on a zero divisor (error_on_division_by_zero) and on the one overflow, MIN / -1.
// By a constant that is neither it fails on no row, whatever the dividend.
static bool IsDivisionByPlainConstant(const BoundFunctionExpression &fn) {
	const string &name = fn.Function().GetName().GetIdentifierName();
	if ((name != "/" && name != "//" && name != "%" && name != "mod" && name != "divide") ||
	    fn.GetChildren().size() != 2 || fn.GetChildren()[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
		return false;
	}
	auto &divisor = fn.GetChildren()[1]->Cast<BoundConstantExpression>().GetValue();
	if (divisor.IsNull() || !divisor.type().IsNumeric()) {
		return false;
	}
	const auto value = divisor.GetValue<double>();
	return value != 0 && value != -1;
}

bool AIExpressionCanThrowNonAI(const Expression &expr, bool constant_divisor_is_safe) {
	switch (expr.GetExpressionClass()) {
	case ExpressionClass::BOUND_FUNCTION: {
		auto &fn = expr.Cast<BoundFunctionExpression>();
		if (BoundCastExpression::IsCast(fn)) {
			if (IsDataDependentCast(fn)) {
				return true;
			}
		} else {
			if (IsAIFunctionName(fn.Function().GetName().GetIdentifierName())) {
				// the call moves or is stripped as a whole, arguments included: nothing inside it is evaluated
				// anywhere it was not (its own request failures are not the query's business here)
				return false;
			}
			// functions are infallible unless they declare otherwise (SetFallible)
			if (fn.Function().GetErrorMode() == FunctionErrors::CAN_THROW_RUNTIME_ERROR &&
			    !IsOverflowOnlyArithmetic(fn) && !IsConstantPatternRegex(fn) &&
			    !(constant_divisor_is_safe && IsDivisionByPlainConstant(fn))) {
				return true;
			}
			if (fn.Function().HasBindLambdaCallback() && fn.BindInfo()) {
				auto body = fn.BindInfo()->Cast<LambdaFunctionData>().GetLambdaExpression();
				if (body && AIExpressionCanThrowNonAI(*body, constant_divisor_is_safe)) {
					return true;
				}
			}
		}
		break;
	}
	case ExpressionClass::BOUND_SUBQUERY:
		return true;
	default:
		break;
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!found && AIExpressionCanThrowNonAI(child, constant_divisor_is_safe)) {
			found = true;
		}
	});
	return found;
}

bool AIMakeKeyInfallible(ClientContext &context, unique_ptr<Expression> &expr) {
	if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		auto &fn = expr->Cast<BoundFunctionExpression>();
		if (BoundCastExpression::IsCast(fn)) {
			auto &child = BoundCastExpression::ChildMutable(fn);
			if (!AIMakeKeyInfallible(context, child)) {
				return false;
			}
			const auto target = BoundCastExpression::TargetType(fn);
			if (BoundCastExpression::CastCanThrow(BoundCastExpression::SourceType(fn), target,
			                                      BoundCastExpression::IsTryCast(fn))) {
				auto inner = std::move(child);
				expr = BoundCastExpression::AddCastToType(context, std::move(inner), target, /*try_cast=*/true);
			}
			return true;
		}
		if (IsAIFunctionName(fn.Function().GetName().GetIdentifierName()) ||
		    (fn.Function().GetErrorMode() == FunctionErrors::CAN_THROW_RUNTIME_ERROR &&
		     !IsOverflowOnlyArithmetic(fn))) {
			return false; // an AI call is never a key; a fallible function has no TRY form
		}
	} else if (expr->GetExpressionClass() == ExpressionClass::BOUND_SUBQUERY) {
		return false;
	}
	bool ok = true;
	ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
		if (ok && !AIMakeKeyInfallible(context, child)) {
			ok = false;
		}
	});
	return ok;
}

bool AIOperatorCanThrowNonAI(const LogicalOperator &op) {
	bool found = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](const unique_ptr<Expression> *e) {
		if (!found && *e && AIExpressionCanThrowNonAI(**e)) {
			found = true;
		}
	});
	return found;
}

// Post-order: does the subtree hold an AI predicate, and is a throwing non-AI expression evaluated at or above one?
static bool SubtreeHasAIThroughCTEs(const LogicalOperator &op, const unordered_map<idx_t, LogicalOperator *> *bodies,
                                    idx_t depth) {
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF && bodies && depth < 16) {
		auto it = bodies->find(op.Cast<LogicalCTERef>().cte_index.index);
		if (it != bodies->end() && SubtreeHasAIThroughCTEs(*it->second, bodies, depth + 1)) {
			return true;
		}
	}
	bool here = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](const unique_ptr<Expression> *e) {
		if (!here && *e && ExpressionHasAIFunction(**e)) {
			here = true;
		}
	});
	if (here) {
		return true;
	}
	for (auto &child : op.children) {
		if (SubtreeHasAIThroughCTEs(*child, bodies, depth)) {
			return true;
		}
	}
	return false;
}

static bool ThrowsAboveAIPredicate(const LogicalOperator &op, bool &ai_below,
                                   const unordered_map<idx_t, LogicalOperator *> *bodies) {
	bool ai_in_children = false;
	// a reference to a CTE the caller will resolve into its body (the demand reduction inlines it, stripped): the
	// predicate hidden in that body counts as below this operator
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF && bodies) {
		auto it = bodies->find(op.Cast<LogicalCTERef>().cte_index.index);
		ai_in_children = it != bodies->end() && SubtreeHasAIThroughCTEs(*it->second, bodies, 0);
	}
	for (auto &child : op.children) {
		bool child_ai = false;
		if (ThrowsAboveAIPredicate(*child, child_ai, bodies)) {
			return true;
		}
		ai_in_children = ai_in_children || child_ai;
	}
	bool ai_here = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](const unique_ptr<Expression> *e) {
		if (!ai_here && *e && ExpressionHasAIFunction(**e)) {
			ai_here = true;
		}
	});
	ai_below = ai_in_children || ai_here;
	// at the predicate's own operator too: WHERE ai_filter(..) AND CAST(txt AS INTEGER) > 3 keeps the cast once the
	// AI conjunct is stripped
	return ai_below && AIOperatorCanThrowNonAI(op);
}

bool AIPlanThrowsAboveAIPredicate(const LogicalOperator &op, const unordered_map<idx_t, LogicalOperator *> *bodies) {
	bool ai_below = false;
	return ThrowsAboveAIPredicate(op, ai_below, bodies);
}

bool AIPlanHasVolatileNonAI(const LogicalOperator &op) {
	if (AIOperatorHasVolatileNonAI(op)) {
		return true;
	}
	for (auto &child : op.children) {
		if (AIPlanHasVolatileNonAI(*child)) {
			return true;
		}
	}
	return false;
}

//! Does `path` name one of the process's own descriptors: /dev/stdin, /dev/fd/N, under any spelling or link?
//! Opening one is not opening the file behind it again on every system. macOS and the BSDs duplicate the
//! descriptor, so two scans share one position in the file and the second finds the end where the first stopped:
//! also over a regular file redirected into the process, which is no pipe. The canonical path tells. Where a
//! second open is a new one (Linux, a file that has a path) it is the file's own path; otherwise it stays in the
//! directory of the descriptors, /dev/fd or on Linux /proc/<pid>/fd.
static bool PathNamesADescriptor(FileSystem &fs, const string &path) {
	const auto canonical = fs.CanonicalizePath(path);
	return StringUtil::StartsWith(canonical, "/dev/fd/") ||
	       (StringUtil::StartsWith(canonical, "/proc/") && StringUtil::Contains(canonical, "/fd/"));
}

//! Is `path` a pipe or a character device (DuckDB's own test, the one its readers use to read such a file until
//! its end), or one of the process's own descriptors?
static bool PathIsReadOnce(FileSystem &fs, const string &path) {
	return fs.IsPipe(path) || PathNamesADescriptor(fs, path);
}

//! Does `value` (an argument of a reader of files: a path, or a list of paths) name such a file as it is written?
static bool ValueNamesAPipe(FileSystem &fs, const Value &value) {
	if (value.IsNull()) {
		return false;
	}
	switch (value.type().id()) {
	case LogicalTypeId::VARCHAR:
		try {
			return PathIsReadOnce(fs, StringValue::Get(value));
		} catch (...) {
			return false; // not a path this file system knows: the files the scan resolved decide
		}
	case LogicalTypeId::LIST:
		for (auto &child : ListValue::GetChildren(value)) {
			if (ValueNamesAPipe(fs, child)) {
				return true;
			}
		}
		return false;
	default:
		return false;
	}
}

//! The readers of files DuckDB ships. Each of them binds its paths into one list of files (MultiFileBindData).
static bool IsFileReader(const LogicalGet &get) {
	const char *const file_readers[] = {"parquet_scan",
	                                    "read_parquet",
	                                    "read_csv",
	                                    "read_csv_auto",
	                                    "read_json",
	                                    "read_json_auto",
	                                    "read_json_objects",
	                                    "read_json_objects_auto",
	                                    "read_ndjson",
	                                    "read_ndjson_auto",
	                                    "read_ndjson_objects",
	                                    "read_text",
	                                    "read_blob"};
	if (!get.bind_data || !get.function.get_bind_info) {
		return false;
	}
	const auto name = StringUtil::Lower(get.function.GetName().GetIdentifierName());
	for (auto reader : file_readers) {
		if (name == reader) {
			return true;
		}
	}
	return false;
}

//! What the file scans of one query open, asked once per scan as it is written: a glob over a corpus of documents
//! holds many files, the planner asks about a scan at every join it looks at, and a copy of a scan resolves the
//! same paths to the same files.
struct AIFileScanVerdicts : public ClientContextState {
	mutex lock;
	unordered_map<string, bool> read_once;

	void QueryEnd(ClientContext &context) override {
		lock_guard<mutex> guard(lock);
		read_once.clear();
	}
};

//! Does a reader of files open a file that can be read once? The path as the query writes it does not tell:
//! DuckDB looks a relative path up in file_search_path, expands ~ to home_directory, a glob and a directory to the
//! files in it, and each of them may be a link. read_text('stdin') under file_search_path = '/dev' is
//! /dev/stdin. So the files are asked that the scan itself resolved when it was bound, the ones it will open.
static bool FileReaderOpensAFileReadOnce(ClientContext &context, const LogicalGet &get) {
	auto &fs = FileSystem::GetFileSystem(context);
	// as written: also a path that names no file yet
	string scan = get.function.GetName().GetIdentifierName();
	for (auto &parameter : get.parameters) {
		if (ValueNamesAPipe(fs, parameter)) {
			return true;
		}
		scan += '\0';
		scan += parameter.ToString();
	}
	auto &list = get.bind_data->Cast<MultiFileBindData>().file_list;
	if (!list) {
		return true; // no list to ask
	}
	// A remote path resolves to remote files, and none of them is a pipe of this machine. Left unexpanded: the
	// listing of a bucket is the scan's to make.
	const auto written = list->GetDisplayFileList();
	bool remote = !written.empty();
	for (auto &path : written) {
		remote = remote && FileSystem::IsRemoteFile(path.path);
	}
	if (remote) {
		return false;
	}
	auto memo = context.registered_state->GetOrCreate<AIFileScanVerdicts>("aisql_file_scan_verdicts");
	{
		lock_guard<mutex> guard(memo->lock);
		auto entry = memo->read_once.find(scan);
		if (entry != memo->read_once.end()) {
			return entry->second;
		}
	}
	bool read_once = false;
	try {
		for (auto &file : list->GetAllFiles()) {
			if (!FileSystem::IsRemoteFile(file.path) && PathIsReadOnce(fs, file.path)) {
				read_once = true;
				break;
			}
		}
	} catch (...) {
		read_once = true; // a file that cannot be looked at is not known to be a plain one
	}
	lock_guard<mutex> guard(memo->lock);
	memo->read_once[scan] = read_once;
	return read_once;
}

bool AIScanIsKnownToRepeat(ClientContext &context, const LogicalGet &get) {
	if (get.GetTable()) {
		return true;
	}
	if (get.function.is_repeatable && get.function.is_repeatable(get.bind_data.get())) {
		return true; // DuckDB's own word: range, generate_series
	}
	// DuckDB's own word ends here (logical_operator_repeatability.cpp: any other table function is UNKNOWN). One
	// more is taken as known: a reader of files all of whose files are plain files, on disk or in an object
	// store. Such a file is the same file for a second scan. A pipe is not, nor one of the process's descriptors.
	// Any other table function may be a stream handed in by a client (an Arrow record batch reader is consumed
	// by its first scan), and is not copied.
	return IsFileReader(get) && !FileReaderOpensAFileReadOnce(context, get);
}

bool AIPlanIsKnownToRepeat(ClientContext &context, const LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_GET && !AIScanIsKnownToRepeat(context, op.Cast<LogicalGet>())) {
		return false;
	}
	for (auto &child : op.children) {
		if (!AIPlanIsKnownToRepeat(context, *child)) {
			return false;
		}
	}
	return true;
}

//! Do the ORDER BY keys `orders` name every column of `input`? Then two rows that tie on the keys are the same
//! row, and the first n in that order are the same rows whichever of the tied ones are kept.
static bool OrdersByEveryColumn(const vector<BoundOrderByNode> &orders, LogicalOperator &input) {
	for (const auto &column : input.GetColumnBindings()) {
		bool is_key = false;
		for (auto &order : orders) {
			if (order.expression->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
			    order.expression->Cast<BoundColumnRefExpression>().Binding() == column) {
				is_key = true;
				break;
			}
		}
		if (!is_key) {
			return false;
		}
	}
	return true;
}

bool AIPlanDrawsItsRows(ClientContext &context, LogicalOperator &op) {
	// A LIMIT keeps the rows that reach it first, and which those are is the execution's business: the groups of
	// a parallel GROUP BY come in any order, and so do a table's rows once insertion order is not preserved. A
	// top-N keeps any of the rows that tie on its last key. Only an order over every column settles it: the 80
	// smallest keys of a DISTINCT key list are the same 80 on every run.
	// A scan that is not known to repeat may return its rows once: whoever reads first has them, and the second
	// reader finds the end (text piped into read_text('/dev/stdin'): the copy read the text and the query's own
	// scan an empty one).
	bool draws = AIOperatorHasVolatileNonAI(op) || (op.type == LogicalOperatorType::LOGICAL_GET &&
	                                                !AIScanIsKnownToRepeat(context, op.Cast<LogicalGet>()));
	if (op.type == LogicalOperatorType::LOGICAL_TOP_N && op.children.size() == 1) {
		draws = draws || !OrdersByEveryColumn(op.Cast<LogicalTopN>().orders, *op.children[0]);
	} else if (op.type == LogicalOperatorType::LOGICAL_LIMIT && op.children.size() == 1) {
		auto &child = *op.children[0];
		draws = draws || child.type != LogicalOperatorType::LOGICAL_ORDER_BY || child.children.size() != 1 ||
		        !OrdersByEveryColumn(child.Cast<LogicalOrder>().orders, *child.children[0]);
	}
	if (draws) {
		return true;
	}
	for (auto &child : op.children) {
		if (AIPlanDrawsItsRows(context, *child)) {
			return true;
		}
	}
	return false;
}

//! The CTEs `op` reads that it does not define itself.
static void CollectOpenCTERefs(const LogicalOperator &op, std::set<idx_t> &refs, std::set<idx_t> &defs) {
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
		refs.insert(op.Cast<LogicalCTERef>().cte_index.index);
	} else if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
		defs.insert(op.Cast<LogicalMaterializedCTE>().table_index.index);
	}
	for (auto &child : op.children) {
		CollectOpenCTERefs(*child, refs, defs);
	}
}

void SemiJoinReducer::InsertReducers(vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> &leaves,
                                     const vector<Edge> &edges, const vector<vector<idx_t>> &scopes) {
	if (leaves.size() < 2 || edges.empty()) {
		return;
	}

	// Map each relation's table_index to its leaf, and estimate each leaf's cardinality.
	std::unordered_map<idx_t, idx_t> table_to_leaf;
	vector<idx_t> leaf_card(leaves.size(), 0);
	for (idx_t i = 0; i < leaves.size(); i++) {
		auto &leaf = leaves[i].get();
		for (auto &binding : leaf->GetColumnBindings()) {
			table_to_leaf[binding.table_index.index] = i;
		}
		// Size for the reduction heuristic. For an AI leaf, use the RELATIONAL cardinality from just below the
		// ai_filter: the planner's ai_filter selectivity is a fabricated default that collapses the leaf's
		// estimate (e.g. 50 -> 10) and would otherwise defeat "reduce the larger relation by the smaller
		// neighbor" -- the reduction textbook Yannakakis always does on the join keys.
		LogicalOperator *card_op = leaf.get();
		if (SubtreeHasAIFunction(*leaf)) {
			for (LogicalOperator *cur = leaf.get(); cur->children.size() == 1;) {
				const bool is_ai = cur->type == LogicalOperatorType::LOGICAL_FILTER && OperatorHasAIFunction(*cur);
				cur = cur->children[0].get();
				if (is_ai) {
					card_op = cur; // node just below an ai_filter: keeps relational filters, drops the AI estimate
				}
			}
		}
		leaf_card[i] = card_op->EstimateCardinality(optimizer.context);
	}
	const bool yann_dbg = AIConfig::Get().debug_log.find("yann") != string::npos;
	if (yann_dbg) {
		for (idx_t i = 0; i < leaves.size(); i++) {
			fprintf(stderr, "[yann] leaf %llu card=%llu sel=%d\n", (unsigned long long)i,
			        (unsigned long long)leaf_card[i], SubtreeHasSelection(*leaves[i].get()) ? 1 : 0);
		}
	}

	// Group edges by (reduced leaf i, reducer leaf j). Stored edge: left = i's column, right = j's column.
	std::map<std::pair<idx_t, idx_t>, vector<Edge>> reductions;
	for (auto &e : edges) {
		auto it_left = table_to_leaf.find(e.left.table_index.index);
		auto it_right = table_to_leaf.find(e.right.table_index.index);
		if (it_left == table_to_leaf.end() || it_right == table_to_leaf.end()) {
			continue;
		}
		const idx_t i = it_left->second;
		const idx_t j = it_right->second;
		if (i == j) {
			continue;
		}
		reductions[{i, j}].push_back(e);
		reductions[{j, i}].push_back({e.right, e.right_type, e.left, e.left_type, e.right_expr, e.left_expr});
	}

	// Apply one reducer: leaves[i] <- leaves[i] SEMI JOIN copy-of-leaves[j] on `redu_edges`. The SEMI join is
	// spliced BELOW leaf i's ai_filter so the LLM predicate runs only on the reduced rows. Returns true if it
	// was actually spliced in (false = a safe skip: non-serializable subplan or a binding mismatch).
	auto apply_reducer = [&](idx_t i, idx_t j, const vector<Edge> &redu_edges) -> bool {
		// The copy keeps leaf j's relational skeleton with its AI predicates stripped: an expression above one of
		// them that can throw (CAST(txt AS INTEGER) AS k over WHERE ai_filter(..)) would run on the rows the
		// predicate rejects ('bad'), which the query never casts. No reduction by such a leaf.
		if (AIPlanThrowsAboveAIPredicate(*leaves[j].get())) {
			return false;
		}
		// The copy of leaf j lands in leaf i. A CTE that encloses j but not i (a looked-past CTE whose main query
		// holds j) is not in scope there, and a scan of it outside its definition fails at execution.
		std::set<idx_t> refs, defs;
		CollectOpenCTERefs(*leaves[j].get(), refs, defs);
		for (const auto cte : refs) {
			const bool encloses_j = std::find(scopes[j].begin(), scopes[j].end(), cte) != scopes[j].end();
			const bool encloses_i = std::find(scopes[i].begin(), scopes[i].end(), cte) != scopes[i].end();
			if (!defs.count(cte) && encloses_j && !encloses_i) {
				return false;
			}
		}
		LogicalOperatorDeepCopy deep_copy(optimizer.binder, nullptr);
		unique_ptr<LogicalOperator> reducer_side;
		if (AIPlanDrawsItsRows(optimizer.context, *leaves[j].get())) {
			// a copy would draw its keys afresh (nextval, random, a sample) or keep other rows of a LIMIT: they
			// would not match the real side, and the rows of leaf i that only the real side joins would be lost
			return false;
		}
		try {
			reducer_side = deep_copy.DeepCopy(leaves[j].get()); // copy leaf j (possibly already reduced)
		} catch (...) {
			return false;
		}
		// Keep only the relational skeleton of the reducer side (see StripAIPredicates).
		if (!AIStripAIPredicates(reducer_side)) {
			return false;
		}
		reducer_side->ResolveOperatorTypes();
		auto original_bindings = leaves[j].get()->GetColumnBindings();
		auto copy_bindings = reducer_side->GetColumnBindings();
		if (original_bindings.size() != copy_bindings.size()) {
			return false;
		}
		auto reducer = make_uniq<LogicalComparisonJoin>(JoinType::SEMI);
		vector<unique_ptr<Expression>> rhs_exprs; // copy-side key columns
		vector<unique_ptr<Expression>> lhs_exprs; // leaf i's key, TRANSLATED as we descend
		for (auto &cp : redu_edges) {
			ColumnBinding copy_binding; // map j's original join column (cp.right) to the copy's column
			bool found = false;
			for (idx_t b = 0; b < original_bindings.size(); b++) {
				if (original_bindings[b] == cp.right) {
					copy_binding = copy_bindings[b];
					found = true;
					break;
				}
			}
			if (!found) {
				return false;
			}
			// The copy side's key, rebound from j's original column to the copy's; a CAST around it is kept.
			unique_ptr<Expression> rhs_key;
			if (cp.right_expr) {
				rhs_key = cp.right_expr->Copy();
				bool rebound = true;
				std::function<void(unique_ptr<Expression> &)> rebind = [&](unique_ptr<Expression> &e) {
					if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
						// every column of j's key, not only the one the edge is filed under (a computed key may read
						// several)
						auto &colref = e->Cast<BoundColumnRefExpression>();
						for (idx_t b = 0; b < original_bindings.size(); b++) {
							if (original_bindings[b] == colref.Binding()) {
								e = make_uniq<BoundColumnRefExpression>(colref.GetReturnType(), copy_bindings[b]);
								return;
							}
						}
						rebound = false;
						return;
					}
					ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression> &child) { rebind(child); });
				};
				rebind(rhs_key);
				if (!rebound) {
					return false;
				}
			} else {
				rhs_key = make_uniq<BoundColumnRefExpression>(cp.right_type, copy_binding);
			}
			lhs_exprs.push_back(cp.left_expr ? cp.left_expr->Copy()
			                                 : make_uniq<BoundColumnRefExpression>(cp.left_type, cp.left));
			rhs_exprs.push_back(std::move(rhs_key));
		}
		if (lhs_exprs.empty()) {
			return false;
		}
		// Descend BELOW leaf i's ai_filter(s) so the LLM predicate runs on the reduced rows. Filter-pushdown
		// (earlier pass) sits the ai_filter on the scan, so without this the SEMI join lands above it and the
		// LLM still fires on every row. A COMPUTED join key (e.g. CAST(SPLIT_PART(id,'_',2) AS INT)) lives in
		// a projection above the ai_filter; stopping there would leave the SEMI above the AI and save nothing
		// (the agent_bench Q6-Q9 fingerprint: ~150 calls where ~9 candidates survive). Instead the key is
		// TRANSLATED through each projection -- a colref to output k becomes a copy of the projection's k-th
		// expression, rebound to below-projection columns -- and the SEMI compares that expression directly.
		auto translate_through_projection = [](unique_ptr<Expression> &expr, LogicalProjection &proj) -> bool {
			bool ok = true;
			std::function<void(unique_ptr<Expression> &)> rewrite = [&](unique_ptr<Expression> &e) {
				if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
					auto &colref = e->Cast<BoundColumnRefExpression>();
					if (colref.Binding().table_index == proj.table_index) {
						const idx_t k = colref.Binding().column_index.GetIndex();
						if (k >= proj.expressions.size()) {
							ok = false;
							return;
						}
						e = proj.expressions[k]->Copy();
					}
					return;
				}
				ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression> &child) { rewrite(child); });
			};
			rewrite(expr);
			return ok;
		};
		// Replace each key column the target input lacks with the column an INNER join's equality equates it to.
		auto swap_to_side = [](unique_ptr<Expression> &expr, LogicalComparisonJoin &join,
		                       const vector<ColumnBinding> &side_bindings) {
			auto in_side = [&](const ColumnBinding &b) {
				return std::find(side_bindings.begin(), side_bindings.end(), b) != side_bindings.end();
			};
			const Expression *root = expr.get();
			std::function<void(unique_ptr<Expression> &)> rewrite = [&](unique_ptr<Expression> &e) {
				if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
					auto &colref = e->Cast<BoundColumnRefExpression>();
					if (in_side(colref.Binding())) {
						return;
					}
					// Inside a COMPUTED key, equal is not interchangeable for an approximate column: -0.0 = 0.0 and NaN
					// = NaN, but their texts (k::VARCHAR) differ, so f(a) can miss what f(b) matched. A bare key
					// column swaps freely: the SEMI then compares it with =, exactly as the join does.
					if (e.get() != root && TypeContainsApproximate(colref.GetReturnType())) {
						return;
					}
					for (auto &cond : join.conditions) {
						if (!cond.IsComparison() || cond.GetComparisonType() != ExpressionType::COMPARE_EQUAL ||
						    cond.GetLHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
						    cond.GetRHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
							continue;
						}
						auto &l = cond.GetLHS().Cast<BoundColumnRefExpression>();
						auto &r = cond.GetRHS().Cast<BoundColumnRefExpression>();
						const BoundColumnRefExpression *other = nullptr;
						if (l.Binding() == colref.Binding() && in_side(r.Binding())) {
							other = &r;
						} else if (r.Binding() == colref.Binding() && in_side(l.Binding())) {
							other = &l;
						}
						if (other && other->GetReturnType() == colref.GetReturnType()) {
							e = make_uniq<BoundColumnRefExpression>(colref.GetReturnType(), other->Binding());
							return;
						}
					}
					return;
				}
				ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression> &child) { rewrite(child); });
			};
			rewrite(expr);
		};
		auto translate_through_groups = [](vector<unique_ptr<Expression>> &exprs, LogicalAggregate &agg) -> bool {
			if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
				return false;
			}
			bool ok = true;
			std::function<void(unique_ptr<Expression> &)> rewrite = [&](unique_ptr<Expression> &e) {
				if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
					auto &colref = e->Cast<BoundColumnRefExpression>();
					if (colref.Binding().table_index == agg.group_index) {
						const idx_t k = colref.Binding().column_index.GetIndex();
						if (k >= agg.groups.size()) {
							ok = false;
							return;
						}
						e = agg.groups[k]->Copy();
					} else {
						ok = false; // an aggregate's result, or a column the aggregate doesn't expose
					}
					return;
				}
				ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression> &child) { rewrite(child); });
			};
			for (auto &e : exprs) {
				rewrite(e);
			}
			return ok;
		};
		auto keys_available = [](const vector<unique_ptr<Expression>> &exprs, const vector<ColumnBinding> &binds) {
			bool all = true;
			for (auto &e : exprs) {
				std::function<void(const Expression &)> walk = [&](const Expression &x) {
					if (x.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
						if (std::find(binds.begin(), binds.end(), x.Cast<BoundColumnRefExpression>().Binding()) ==
						    binds.end()) {
							all = false;
						}
						return;
					}
					ExpressionIterator::EnumerateChildren(x, [&](const Expression &c) { walk(c); });
				};
				walk(*e);
			}
			return all;
		};
		// WHERE the SEMI lands decides whether it is worth anything: above the AI predicate it
		// prunes only rows the LLM has already been paid for. `below_ai` records whether the
		// descent actually got underneath one. Without it a reduction that lands uselessly is
		// indistinguishable in the log from one that works -- which cost two wrong diagnoses of
		// the CTE-boundary failure before it existed.
		bool below_ai = false;
		unique_ptr<LogicalOperator> *target = &leaves[i].get();
		vector<unique_ptr<Expression>> target_exprs;
		for (auto &e : lhs_exprs) {
			target_exprs.push_back(e->Copy());
		}
		// The descent crosses only operators a key-equality SEMI join commutes with: a per-row operator
		// (projection, filter, an AI region computing a column, a sort) and a plain DISTINCT (removing rows
		// whose key no partner has, before or after deduplication, leaves the same rows). It STOPS at every
		// other unary operator -- a LIMIT / TOP_N, a window function, DISTINCT ON, a sample, an aggregate --
		// because those depend on the rows the reduction would remove: `(... WHERE ai_filter(x) ORDER BY id
		// LIMIT 1) JOIN hot`, reduced below the limit, returns the first SURVIVING passer instead of the first
		// passer (empty when that one has no partner), and a row_number() changes value. Key availability
		// alone is not a commutation rule. Two more cross: a GROUP BY whose key reads only grouping columns
		// (it removes whole groups, so a surviving group's aggregates and any HAVING over them are unchanged;
		// translate_through_groups refuses a key on an aggregate's result), and a join inside the leaf, below.
		auto commutes_with_semi = [](const LogicalOperator &node) {
			switch (node.type) {
			case LogicalOperatorType::LOGICAL_PROJECTION:
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER_BY:
				return true;
			case LogicalOperatorType::LOGICAL_DISTINCT:
				return node.Cast<LogicalDistinct>().distinct_type == DistinctType::DISTINCT;
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
				return true;
			case LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR:
				return LogicalAIRegion::Is(node);
			default:
				return false;
			}
		};
		for (unique_ptr<LogicalOperator> *cur = &leaves[i].get(); *cur;) {
			auto &node = **cur;
			// an operator that DRAWS (nextval() AS v, WHERE random() < p, ORDER BY random(), a join ON ... AND
			// random() < p) evaluates once per row it sees: a SEMI underneath changes which rows draw, so the values
			// the join keeps change (DuckDB's own pushdown stops at a volatile projection for the same reason). The
			// SEMI stays above.
			if (AIOperatorHasVolatileNonAI(node)) {
				break;
			}
			if (node.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && node.children.size() == 2) {
				// A join inside the leaf (a CTE's own join, below its DISTINCT): continue into the input that
				// supplies every key column, if dropping that input's non-joining rows drops exactly the output rows
				// with those keys -- either side of an INNER join, the preserved side of an outer, SEMI or ANTI join.
				// Through an INNER join a key column may also be swapped for the column its equality condition equates
				// it to, so the descent can reach the input holding the AI stage (filter pushdown may have put the
				// other side's column in the key).
				auto &join = node.Cast<LogicalComparisonJoin>();
				const auto join_type = join.join_type;
				optional_idx side;
				vector<unique_ptr<Expression>> side_exprs;
				for (idx_t pass = 0; pass < 2 && !side.IsValid(); pass++) {
					for (idx_t k = 0; k < 2 && !side.IsValid(); k++) {
						// first pass: only an input with an AI stage below; second: any
						if (pass == 0 && !SubtreeHasAIFunction(*node.children[k])) {
							continue;
						}
						const bool preserved = join_type == JoinType::INNER || JoinPreservesChild(join_type, k);
						if (!preserved) {
							continue;
						}
						const auto child_bindings = node.children[k]->GetColumnBindings();
						vector<unique_ptr<Expression>> exprs;
						for (auto &e : lhs_exprs) {
							exprs.push_back(e->Copy());
						}
						if (join_type == JoinType::INNER) {
							for (auto &e : exprs) {
								swap_to_side(e, join, child_bindings);
							}
						}
						if (keys_available(exprs, child_bindings)) {
							side = k;
							side_exprs = std::move(exprs);
						}
					}
				}
				if (!side.IsValid()) {
					break;
				}
				lhs_exprs = std::move(side_exprs);
				cur = &node.children[side.GetIndex()];
				continue;
			}
			if (node.children.size() != 1 || !commutes_with_semi(node)) {
				break;
			}
			vector<unique_ptr<Expression>> next;
			for (auto &e : lhs_exprs) {
				next.push_back(e->Copy());
			}
			if (node.type == LogicalOperatorType::LOGICAL_PROJECTION) {
				bool ok = true;
				for (auto &e : next) {
					if (!translate_through_projection(e, node.Cast<LogicalProjection>())) {
						ok = false;
						break;
					}
				}
				if (!ok) {
					break;
				}
			} else if (node.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
				// A key over GROUPING columns commutes with the grouping (a DISTINCT is a GROUP BY without aggregates):
				// dropping input rows whose group key can't join drops exactly the groups that can't. A key reading an
				// aggregate's result can't move below it.
				if (!translate_through_groups(next, node.Cast<LogicalAggregate>())) {
					break;
				}
			}
			if (!keys_available(next, node.children[0]->GetColumnBindings())) {
				break;
			}
			// A key that became fallible on the way down (k = CAST(txt AS INTEGER) in a projection) is computed
			// natively only on the rows that reach that projection; a SEMI below the AI predicate would compute it on
			// the rows it rejects ('bad' throws). Its casts become TRY casts -- the same value where the cast
			// succeeds, NULL (so no match) where the query would have thrown -- and a fallible function ends the
			// descent, the SEMI landing above.
			if (std::any_of(next.begin(), next.end(),
			                [&](unique_ptr<Expression> &e) { return !AIMakeKeyInfallible(optimizer.context, e); })) {
				break;
			}
			lhs_exprs = std::move(next);
			// An AI PROJECTION (ai_complete/ai_classify/... computed per row, e.g. MMQA q1's director
			// extraction in a CTE) is an LLM stage exactly like an ai_filter: once the keys have translated
			// through it -- its pass-through column IS the join key -- the SEMI belongs underneath, so the
			// projection computes only the rows the join keeps. Landing above it prunes rows already paid for.
			const bool is_ai_stage = (node.type == LogicalOperatorType::LOGICAL_FILTER ||
			                          node.type == LogicalOperatorType::LOGICAL_PROJECTION) &&
			                         OperatorHasAIFunction(node);
			cur = &node.children[0];
			if (is_ai_stage) {
				below_ai = true;
				target = cur;
				target_exprs.clear();
				for (auto &e : lhs_exprs) {
					target_exprs.push_back(e->Copy());
				}
			}
		}
		for (idx_t k = 0; k < target_exprs.size(); k++) {
			reducer->conditions.push_back(
			    JoinCondition(std::move(target_exprs[k]), std::move(rhs_exprs[k]), ExpressionType::COMPARE_EQUAL));
		}
		reducer->children.push_back(std::move(*target));
		reducer->children.push_back(std::move(reducer_side));
		reducer->ResolveOperatorTypes();
		*target = std::move(reducer);
		if (yann_dbg) {
			fprintf(stderr, "[yann]   landed below_ai=%d\n", below_ai ? 1 : 0);
		}
		return true;
	};

	// THE ORDER. Leaf i takes a copy of leaf j as j is at that moment, so what j has been reduced by so far is
	// what reaches i: reducing the drivers by the results before the results have been reduced by the races
	// leaves the races' year filter out of the drivers for good (SWAN 2.0 formula_1-22: the predicate asked 82
	// drivers where the join admits 35). The rows that cost calls are those of the leaves with an AI stage, so
	// the reductions run TOWARD those leaves first, the farthest edges before the nearer ones (each leaf has
	// then been reduced by everything behind it when it reduces the next one), then between leaves at the same
	// distance, then away from them. A cluster without such a leaf keeps the order of the edge map.
	const idx_t n_leaves = leaves.size();
	vector<idx_t> dist(n_leaves, DConstants::INVALID_INDEX); // join edges to the nearest leaf with an AI stage
	vector<idx_t> frontier;
	for (idx_t l = 0; l < n_leaves; l++) {
		if (SubtreeHasAIFunction(*leaves[l].get())) {
			dist[l] = 0;
			frontier.push_back(l);
		}
	}
	const bool ai_leaves = !frontier.empty();
	for (idx_t head = 0; head < frontier.size(); head++) {
		const idx_t u = frontier[head];
		for (auto &kv : reductions) {
			const idx_t v = kv.first.second;
			if (kv.first.first == u && dist[v] == DConstants::INVALID_INDEX) {
				dist[v] = dist[u] + 1;
				frontier.push_back(v);
			}
		}
	}
	vector<std::pair<idx_t, idx_t>> order;
	for (auto &kv : reductions) {
		order.push_back(kv.first);
	}
	if (ai_leaves) {
		// (phase, position in it): 0 = toward an AI stage, far leaves first; 1 = between equals; 2 = away, near first
		auto rank = [&](const std::pair<idx_t, idx_t> &key) {
			const idx_t di = MinValue<idx_t>(dist[key.first], n_leaves),
			            dj = MinValue<idx_t>(dist[key.second], n_leaves);
			if (di < dj) {
				return std::make_pair(idx_t(0), n_leaves - di);
			}
			return di == dj ? std::make_pair(idx_t(1), idx_t(0)) : std::make_pair(idx_t(2), di);
		};
		std::stable_sort(
		    order.begin(), order.end(),
		    [&](const std::pair<idx_t, idx_t> &a, const std::pair<idx_t, idx_t> &b) { return rank(a) < rank(b); });
	}

	// FIXED POINT: apply reducers until none is new. A leaf reduced in one pass then CARRIES its reducer's
	// selection, so later it can reduce a neighbor -- this is how a far-end relational predicate propagates
	// through intermediate tables to shrink the AI table. Result-preserving regardless of order: every reducer is a
	// SEMI join that only drops non-joining tuples. `applied` fires each (i,j) at most once, so it's idempotent and
	// terminates (finite pairs, monotonically growing).
	// Each pair fires ONCE, on purpose: a reducer is a deep copy of leaf j with everything j has been reduced by,
	// so firing a pair again for what j learned later nests copies inside copies. Tried and removed: on a
	// twelve-table cluster (agent_bench Q26) it took the plan from 315 operators to 4,221 and the query from 27 s
	// to 45 s for one reduction more. The order above is what carries a far filter to the AI table.
	std::set<std::pair<idx_t, idx_t>> applied;
	bool changed = true;
	while (changed) {
		changed = false;
		for (auto &key : order) {
			if (applied.count(key)) {
				continue;
			}
			const idx_t i = key.first;  // reduced (kept) leaf
			const idx_t j = key.second; // reducer (build) leaf
			// NOTE: a reducer side estimated at ZERO rows used to be skipped as a degenerate
			// estimate. That inverts the guard's purpose: an empty neighbour is the case where
			// reduction is worth MOST, since the semi-join eliminates everything downstream. It
			// is also correct either way -- a semi-join only drops rows that join nothing, so a
			// wrong estimate costs a useless semi-join, never a wrong answer. agent_bench Q30:
			// the supplier predicate ran on all 50 suppliers while its join admitted none,
			// because the key subquery estimated 0 and the reduction was skipped.
			// Base heuristic: reduce a larger relation by a strictly smaller neighbor. Plus: reduce ANY leaf by
			// a SELECTIVE neighbor (one that carries -- or, after its own reduction in an earlier pass, has
			// inherited -- a relational selection), even when it has more rows (a filtered dimension has few
			// DISTINCT join keys). This must apply to non-AI intermediate tables too, so a far-end predicate
			// propagates through the middle of a chain to reach the AI table. Yannakakis only runs when the
			// cluster carries an AI function, so this stays scoped to AI queries; and reducing extra tables is
			// result-preserving (a SEMI join drops only non-joining tuples).
			bool do_reduce = leaf_card[j] < leaf_card[i];
			if (!do_reduce && SubtreeHasSelection(*leaves[j].get())) {
				do_reduce = true;
			}
			// Reducing BY an AI-bearing neighbour is allowed: the build copy keeps only that
			// neighbour's RELATIONAL skeleton (StripAIPredicates), so no LLM predicate is duplicated
			// and the reduction stays result-preserving (a semi-join against a superset). Blanket
			// refusal used to cost real pruning once CTE inlining spread AI expressions across the
			// join graph -- agent_bench Q22 showed the reducer WANTING to reduce (card_j=20 <
			// card_i=31) and refusing, which left the 2018 review/tip selectivity stranded.
			// A reduction whose AI calls are not strippable is skipped inside apply_reducer.
			if (yann_dbg) {
				fprintf(stderr, "[yann] reduce leaf %llu <- %llu? card_i=%llu card_j=%llu sel_j=%d -> %s\n",
				        (unsigned long long)i, (unsigned long long)j, (unsigned long long)leaf_card[i],
				        (unsigned long long)leaf_card[j], SubtreeHasSelection(*leaves[j].get()) ? 1 : 0,
				        do_reduce ? "YES" : "no");
			}
			if (!do_reduce) {
				continue; // may become reducible once j is itself reduced -- re-checked next pass
			}
			applied.insert(key); // attempt this pair once
			const bool spliced = apply_reducer(i, j, reductions[key]);
			if (yann_dbg) {
				fprintf(stderr, "[yann]   apply %llu <- %llu spliced=%d\n", (unsigned long long)i,
				        (unsigned long long)j, spliced ? 1 : 0);
			}
			if (spliced) {
				changed = true; // a leaf changed -> re-scan; its neighbors may now be reducible
			}
		}
	}
}

void SemiJoinReducer::ReduceTree(unique_ptr<LogicalOperator> &op, bool ai_above) {
	// An AI function in this operator makes the whole subtree "below an AI filter".
	const bool below_ai = ai_above || OperatorHasAIFunction(*op);
	if (IsClusterNode(*op)) {
		// Reduce this cluster when an AI filter sits above it or is embedded in its joins.
		const bool reduce = ai_above || ClusterHasAIFunction(*op);
		vector<std::reference_wrapper<unique_ptr<LogicalOperator>>> leaves;
		vector<Edge> edges;
		leaf_scopes.clear();
		scope_stack.clear();
		GatherCluster(op, leaves, edges);
		const auto scopes = std::move(leaf_scopes);
		for (auto &leaf : leaves) {
			ReduceTree(leaf.get(), below_ai); // handle nested clusters first
		}
		if (reduce) {
			InsertReducers(leaves, edges, scopes);
		}
	} else {
		// Not reducing here: just keep descending (this is the normal path for AI-free queries).
		for (auto &child : op->children) {
			ReduceTree(child, below_ai);
		}
	}
}

unique_ptr<LogicalOperator> SemiJoinReducer::Optimize(unique_ptr<LogicalOperator> op) {
	// ai_semi_reduce (default true): reduce joins feeding semantic operators. The pipeline-wide
	// early-out already skips pure-relational plans.
	if (!AIBoolSetting(optimizer.context, "ai_semi_reduce", true)) {
		return op;
	}
	// A leaf's own AI stage (an ai_filter pushed down into it, or an AI projection feeding the join) counts
	// regardless of the pull-up flag: the reduction shrinks that leaf's LLM input either way.
	check_leaves = true;
	ReduceTree(op, false);
	return op;
}

} // namespace duckdb
