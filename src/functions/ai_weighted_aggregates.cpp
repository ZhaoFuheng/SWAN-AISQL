#include "ai_weighted_aggregates.hpp"

#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/vector_iterator.hpp"
#include "duckdb/common/vector/vector_writer.hpp"
#include "duckdb/function/aggregate_state.hpp"
#include "duckdb/function/builtin_function_lookup.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"

namespace duckdb {

namespace {

//! The query's aggregate as it was bound, with its bind data: every callback of the weighted form runs it.
struct AIWeightedBindData : public FunctionData {
	AIWeightedBindData(BoundAggregateFunction inner_p, unique_ptr<FunctionData> inner_bind_p)
	    : inner(std::move(inner_p)), inner_bind(std::move(inner_bind_p)) {
	}

	BoundAggregateFunction inner;
	unique_ptr<FunctionData> inner_bind;

public:
	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<AIWeightedBindData>(inner, inner_bind ? inner_bind->Copy() : nullptr);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<AIWeightedBindData>();
		return inner == other.inner && FunctionData::Equals(inner_bind.get(), other.inner_bind.get());
	}
};

idx_t WeightedStateSize(AggregateStateInput &input) {
	auto &bind = input.bind_data->Cast<AIWeightedBindData>();
	return bind.inner.GetStateSize(bind.inner_bind.get());
}

void WeightedStateInit(AggregateStateInput &input, data_ptr_t *states, idx_t count) {
	auto &bind = input.bind_data->Cast<AIWeightedBindData>();
	AggregateStateInput inner_input(bind.inner, bind.inner_bind.get());
	bind.inner.GetStateInitCallback()(inner_input, states, count);
}

void WeightedDestroyStates(const AIWeightedBindData &bind, Vector &states, ArenaAllocator &allocator, idx_t count) {
	if (!bind.inner.HasStateDestructorCallback()) {
		return;
	}
	AggregateInputData destroy_input(bind.inner, bind.inner_bind.get(), allocator);
	bind.inner.GetStateDestructorCallback()(states, destroy_input, count);
}

//! inputs = the aggregate's own arguments, then the weight. Each row is taken in by a state of its own, which is
//! then combined into the row's group `weight` times; a NULL weight (the graph never emits one) adds nothing.
void WeightedUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count, Vector &states,
                    idx_t count) {
	D_ASSERT(input_count >= 1);
	if (count == 0) {
		return;
	}
	auto &bind = aggr_input_data.bind_data->Cast<AIWeightedBindData>();
	auto &inner = bind.inner;
	const idx_t state_size = AlignValue<idx_t>(inner.GetStateSize(bind.inner_bind.get()));
	auto row_states = make_unsafe_uniq_array<data_t>(count * state_size);

	Vector source(LogicalType::POINTER);
	Vector target(LogicalType::POINTER);
	{
		auto group_states = states.Values<data_ptr_t>();
		auto source_writer = FlatVector::Writer<data_ptr_t>(source, count);
		auto target_writer = FlatVector::Writer<data_ptr_t>(target, count);
		AggregateStateInput state_input(inner, bind.inner_bind.get());
		for (idx_t i = 0; i < count; i++) {
			data_ptr_t row_state = row_states.get() + i * state_size;
			inner.GetStateInitCallback()(state_input, &row_state, 1);
			source_writer.WriteValue(row_state);
			target_writer.WriteValue(group_states[i].GetValue());
		}
	}
	try {
		AggregateInputData update_input(inner, bind.inner_bind.get(), aggr_input_data.allocator);
		inner.GetStateUpdateCallback()(inputs, update_input, input_count - 1, source, count);
		AggregateInputData combine_input(inner, bind.inner_bind.get(), aggr_input_data.allocator,
		                                 AggregateCombineType::ALLOW_DESTRUCTIVE);
		combine_input.combine_multiplicities = inputs[input_count - 1];
		inner.GetStateCombineCallback()(source, target, combine_input, count);
	} catch (...) {
		WeightedDestroyStates(bind, source, aggr_input_data.allocator, count);
		throw;
	}
	WeightedDestroyStates(bind, source, aggr_input_data.allocator, count);
}

void WeightedCombine(Vector &source, Vector &target, AggregateInputData &aggr_input_data, idx_t count) {
	auto &bind = aggr_input_data.bind_data->Cast<AIWeightedBindData>();
	AggregateInputData inner_input(bind.inner, bind.inner_bind.get(), aggr_input_data.allocator,
	                               aggr_input_data.combine_type);
	inner_input.combine_multiplicities = aggr_input_data.combine_multiplicities;
	bind.inner.GetStateCombineCallback()(source, target, inner_input, count);
}

//! The aggregate's own finalize: its result, or in export mode its state.
void WeightedFinalize(Vector &states, AggregateFinalizeInputData &finalize_input, Vector &result, idx_t count,
                      idx_t offset) {
	auto &bind = finalize_input.bind_data->Cast<AIWeightedBindData>();
	AggregateFinalizeInputData inner_input(bind.inner, bind.inner_bind.get(), finalize_input.allocator);
	bind.inner.GetStateFinalizeCallback()(states, inner_input, result, count, offset);
}

void WeightedDestroy(Vector &states, AggregateInputData &aggr_input_data, idx_t count) {
	auto &bind = aggr_input_data.bind_data->Cast<AIWeightedBindData>();
	WeightedDestroyStates(bind, states, aggr_input_data.allocator, count);
}

bool NameIsOneOf(const BoundAggregateExpression &aggr, std::initializer_list<const char *> names) {
	const auto &name = aggr.Function().GetName();
	for (const auto *candidate : names) {
		if (name == candidate) {
			return true;
		}
	}
	return false;
}

} // namespace

bool AIAggregateIgnoresDuplicates(const BoundAggregateExpression &aggr) {
	if (aggr.IsDistinct()) {
		return true;
	}
	// one argument only: max(x, n) and min(x, n) return the n largest or smallest values, copies included
	return aggr.GetChildren().size() == 1 && NameIsOneOf(aggr, {"min", "max", "bool_and", "bool_or"});
}

bool AIAggregateIgnoresCopies(const BoundAggregateExpression &aggr) {
	if (AIAggregateIgnoresDuplicates(aggr)) {
		return true;
	}
	if (aggr.GetChildren().size() == 1) {
		return NameIsOneOf(aggr, {"bit_and", "bit_or", "any_value", "first", "last", "approx_count_distinct"});
	}
	// the three-argument forms return the top n rows, copies included
	return aggr.GetChildren().size() == 2 && NameIsOneOf(aggr, {"arg_min", "arg_max", "arg_min_null", "arg_max_null"});
}

bool AICanWeighAggregate(const BoundAggregateExpression &aggr) {
	if (aggr.IsDistinct() || aggr.GetOrderBys() || aggr.IsVolatile()) {
		return false;
	}
	auto &function = aggr.Function();
	if (!function.HasStateSizeCallback() || !function.HasStateInitCallback() || !function.HasStateUpdateCallback() ||
	    !function.HasStateCombineCallback() || !function.HasStateFinalizeCallback()) {
		return false;
	}
	// The aggregates whose combine step takes a repeat count (their states add up): a function outside this list
	// may combine once whatever the count says, so it keeps reading every copy.
	if (aggr.GetChildren().empty()) {
		return NameIsOneOf(aggr, {"count_star"});
	}
	// Covariance, correlation and the regression family keep counts, means and co-moments, and merge two states by
	// them: a state merged with itself is the state of twice the rows. Their combine has no repeat count of its
	// own, so DuckDB reaches a count of n by doubling (log n merges).
	if (aggr.GetChildren().size() == 2) {
		return NameIsOneOf(aggr, {"covar_pop", "covar_samp", "corr", "regr_avgx", "regr_avgy", "regr_count",
		                          "regr_intercept", "regr_r2", "regr_slope", "regr_sxx", "regr_sxy", "regr_syy"});
	}
	if (aggr.GetChildren().size() != 1) {
		return false;
	}
	// count_if is a sum over BOOLEAN under another name; the variance family, the standard error, skewness and
	// kurtosis merge by their moments; the compensated sums add up; a product multiplies
	if (NameIsOneOf(aggr, {"count", "count_if", "stddev", "stddev_samp", "stddev_pop", "variance", "var_samp",
	                       "var_pop", "sem", "skewness", "kurtosis", "kurtosis_pop", "product", "fsum", "sumkahan",
	                       "kahan_sum", "favg"})) {
		return true;
	}
	// n equal values XOR to the value or to zero; the bit-string form keeps another kind of state
	if (NameIsOneOf(aggr, {"bit_xor"})) {
		return aggr.GetChildren()[0]->GetReturnType().IsIntegral();
	}
	if (!NameIsOneOf(aggr, {"sum", "sum_no_overflow", "avg"})) {
		return false;
	}
	switch (aggr.GetChildren()[0]->GetReturnType().id()) {
	case LogicalTypeId::BOOLEAN:
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::DECIMAL:
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
	case LogicalTypeId::INTERVAL:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_TZ:
	case LogicalTypeId::TIME:
	case LogicalTypeId::TIME_TZ:
		return true;
	default:
		return false;
	}
}

//! A sum over a 16-bit integer keeps a 64-bit state: enough for any number of rows a plan can read, not for every
//! multiplicity a graph can hold. The same sum over the value as a BIGINT has a HUGEINT state and the same HUGEINT
//! result, so it stays exact. Null when `aggr` is not such a sum, or hands its state on (the state's type is then
//! part of the plan above).
static unique_ptr<BoundAggregateExpression> WidenNarrowSum(ClientContext &context,
                                                           const BoundAggregateExpression &aggr) {
	if (aggr.StateExportMode() != AggregateStateExportMode::NONE || !NameIsOneOf(aggr, {"sum"}) ||
	    aggr.GetChildren().size() != 1 || aggr.GetChildren()[0]->GetReturnType().id() != LogicalTypeId::SMALLINT) {
		return nullptr;
	}
	vector<unique_ptr<Expression>> children;
	children.push_back(BoundCastExpression::AddCastToType(context, aggr.GetChildren()[0]->Copy(), LogicalType::BIGINT));
	FunctionBinder binder(context);
	auto widened =
	    binder.BindAggregateFunction(GetBuiltinAggregateFunction(context, "sum", {LogicalType::BIGINT}),
	                                 std::move(children), aggr.GetFilter() ? aggr.GetFilter()->Copy() : nullptr);
	if (widened->GetReturnType() != aggr.GetReturnType() || !AICanWeighAggregate(*widened)) {
		return nullptr;
	}
	return widened;
}

unique_ptr<Expression> AIWeighAggregate(ClientContext &context, const BoundAggregateExpression &original,
                                        unique_ptr<Expression> weight) {
	D_ASSERT(AICanWeighAggregate(original));
	D_ASSERT(weight->GetReturnType().id() == LogicalTypeId::BIGINT);
	const auto widened = WidenNarrowSum(context, original);
	auto &aggr = widened ? *widened : original;
	auto &inner = aggr.Function();
	auto arguments = inner.GetArguments();
	arguments.push_back(LogicalType::BIGINT);
	// The result type is the EXPRESSION's: where DuckDB swapped the implementation in (statistics propagation gives
	// a DECIMAL sum the no-overflow integer kernel), the function still says HUGEINT and the expression DECIMAL.
	AggregateFunction definition(Identifier("ai_weighted_" + inner.GetName().GetIdentifierName()), arguments,
	                             aggr.GetReturnType(), WeightedStateSize, WeightedStateInit, WeightedUpdate,
	                             WeightedCombine, WeightedFinalize, inner.GetNullHandling(),
	                             AggregateFunction::NoClusterUpdate(), AggregateFunction::NoBind(),
	                             inner.HasStateDestructorCallback() ? WeightedDestroy : nullptr);
	definition.SetStability(inner.GetStability());
	definition.SetOrderDependent(AggregateOrderDependent::NOT_ORDER_DEPENDENT);

	vector<unique_ptr<Expression>> children;
	for (auto &child : aggr.GetChildren()) {
		children.push_back(child->Copy());
	}
	children.push_back(std::move(weight));
	auto bind_data = make_uniq<AIWeightedBindData>(inner, aggr.BindInfo() ? aggr.BindInfo()->Copy() : nullptr);
	auto result = make_uniq<BoundAggregateExpression>(BoundAggregateFunction(definition), std::move(children),
	                                                  aggr.GetFilter() ? aggr.GetFilter()->Copy() : nullptr,
	                                                  std::move(bind_data), AggregateType::NON_DISTINCT);
	// an aggregate that hands its state on (EXPORT_STATE) still does: the finalize above is the state's serializer
	result->StateExportModeMutable() = original.StateExportMode();
	result->SetAlias(original.GetAlias());
	D_ASSERT(result->GetReturnType() == original.GetReturnType());
	return std::move(result);
}

} // namespace duckdb
