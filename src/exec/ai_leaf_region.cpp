#include "exec/ai_leaf_region.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "filter_tree_order.hpp"
#include "ai_client.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "optimizer/ai_filter_tree_build.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <chrono>

namespace duckdb {

//! Weight of the model's prediction against observed verdicts in the prefix-cache write decision (answers).
static constexpr double PASS_RATE_PRIOR = 4.0;

idx_t AILeafRegionState::GateLabels() {
	static const idx_t labels = [] {
		const char *env = std::getenv("AI_LEAF_GATE_LABELS");
		const int64_t n = env ? std::atoll(env) : 0;
		return n > 0 ? static_cast<idx_t>(n) : static_cast<idx_t>(20);
	}();
	return labels;
}

AILeafRegionState::AILeafRegionState(ClientContext &context, const BoundFunctionExpression &eval_call,
                                     const vector<LogicalType> &child_types_p, int64_t limit,
                                     vector<idx_t> limit_distinct_cols)
    : context(context), call(eval_call), tree(AILeafTree(eval_call)), n(AILeafCount(eval_call)), limit(limit),
      wave_cap(limit >= 0
                   ? MaxValue<idx_t>(MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1), NumericCast<idx_t>(limit))
                   : STANDARD_VECTOR_SIZE),
      distinct_cols(std::move(limit_distinct_cols)), query_text(context.GetCurrentQuery()), child_types(child_types_p),
      leaves(n), landed(n, 0), observed_n(n, 0), observed_true(n, 0), async_inflight(n, 0),
      evaluator(make_uniq<AILeafUnitEvaluator>(eval_call)) {
	for (idx_t l = 0; l < n; l++) {
		leaves[l].key_cols = AILeafKeyCols(eval_call, l);
		leaves[l].stage.Initialize(Allocator::Get(context), child_types);
	}
	// the operand each leaf's prompt leads with (the convention: the shared input first). Only ai_filter
	// leaves share a span: another function's request has its own system prompt and schema, so the same
	// input under it is another span, and its reads must not be counted on.
	lead_key.assign(n, string());
	sum_logit_pask.assign(n, 0.0);
	for (idx_t l = 0; l < n; l++) {
		lead_key[l] = evaluator->LeafKind(l) == 'F' ? AILeafLeadKey(eval_call, l) : string();
	}
	has_partner.assign(n, 0);
	for (idx_t l = 0; l < n; l++) {
		for (idx_t k = 0; k < n && !has_partner[l]; k++) {
			has_partner[l] = k != l && !lead_key[l].empty() && lead_key[l] == lead_key[k] ? 1 : 0;
		}
	}
}

AILeafRegionState::~AILeafRegionState() = default;

vector<idx_t> AILeafRegionState::DistinctPerLeaf() const {
	vector<idx_t> out;
	for (auto &leaf : leaves) {
		out.push_back(leaf.reps.size());
	}
	return out;
}

// Texts + predictions for the staged new reps of leaf `l` (one batched embed), then clear the stage.
void AILeafRegionState::FlushStage(idx_t l) {
	auto &leaf = leaves[l];
	if (leaf.stage.size() == 0) {
		return;
	}
	AILeafTexts fresh;
	AILeafBuildTexts(context, call, l, leaf.stage, fresh);
	if (AIConfig::Get().debug_log.find("leaftexts") != string::npos) {
		for (idx_t i = 0; i < MinValue<idx_t>(fresh.Size(), 4); i++) {
			fprintf(stderr, "[leaf %llu rep %u] valid=%d prompt=%s\n", (unsigned long long)l, leaf.stage_reps[i],
			        (int)fresh.valid[i], fresh.prompt[i].substr(0, 60).c_str());
		}
	}
	// Embed once per rep (batched, cold or warm): the feature stays on the rep, so every later
	// re-prediction is a forward pass and never a request. A single-leaf tree has nothing to order, so its
	// reps carry no feature (neutral p, no training example): MOVIE's LIMIT queries spent more time in these
	// per-slice embed requests than in the model calls they never influenced.
	vector<vector<float>> feats;
	const uint64_t step = AISelectivityTrainSteps();
	const auto t0 = std::chrono::steady_clock::now();
	if (n > 1) {
		AILeafFeatures(call, fresh, query_text, feats);
	} else {
		feats.assign(fresh.Size(), vector<float>());
	}
	t_embed += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	// One blocked forward pass for the slice's new reps (same values as one pass per rep).
	vector<const vector<float> *> feat_ptrs(feats.size());
	for (idx_t i = 0; i < feats.size(); i++) {
		feat_ptrs[i] = &feats[i];
	}
	vector<double> p_fresh;
	AILeafPredictFeatures(feat_ptrs, p_fresh);
	for (idx_t i = 0; i < fresh.Size(); i++) {
		auto &rep = leaf.reps[leaf.stage_reps[i]];
		rep.feat = std::move(feats[i]);
		rep.p = p_fresh[i];
		rep.p_step = step;
		rep.cost = fresh.cost[i];
		rep.valid = fresh.valid[i] != 0;
		if (!rep.valid) {
			// A NULL prompt is decided without a call: the leaf's answer is NULL, and its wrapper may turn that
			// into a verdict (`ai_filter(a) IS NULL`, coalesce); a bare call stays a NULL (unknown) leaf.
			const AITriState v = evaluator->NullOutcome(context, l);
			rep.state = 3;
			if (v != AITriState::TRI_NULL) {
				rep.valid = true;
				rep.verdict = v == AITriState::TRI_TRUE ? 1 : 0;
			}
		}
		D_ASSERT(leaf.texts.Size() == leaf.stage_reps[i]);
		leaf.texts.prompt.push_back(std::move(fresh.prompt[i]));
		leaf.texts.pred_text.push_back(std::move(fresh.pred_text[i]));
		leaf.texts.input_text.push_back(std::move(fresh.input_text[i]));
		leaf.texts.cost.push_back(fresh.cost[i]);
		leaf.texts.valid.push_back(fresh.valid[i]);
		leaf.texts.lead_span.push_back(i < fresh.lead_span.size() ? std::move(fresh.lead_span[i]) : string());
		leaf.texts.head = fresh.head;
		AIDebugSelectivityKnob(leaf.texts.prompt.back(), rep.p); // test knob: a pinned prediction
	}
	leaf.stage.Reset();
	leaf.stage_reps.clear();
}

idx_t AILeafRegionState::Append(DataChunk &chunk, idx_t limit_floor, bool &limit_met) {
	const idx_t count = chunk.size();
	const idx_t rows_before = row_result.size();
	limit_met = false;
	// Rows ingested per slice before the region embeds, decides and dispatches. Slicing lets the first
	// calls start after the first slice's features instead of the chunk's (500 CLIP image embeds are ~80 s
	// of ingest time), and lets this query's own verdicts order the later rows: text regions too (agent_bench
	// Q17 237 -> 156 calls for +4-7 s).
	// SET ai_leaf_slice_rows (default 20). A smaller slice commits fewer rows to their first leaf while cold.
	const idx_t kSliceRows = MaxValue<idx_t>(AIConfig::Get().leaf_slice_rows, 1);
	for (idx_t begin = 0; begin < count;) {
		const idx_t slice = MinValue<idx_t>(kSliceRows, count - begin);
		if (begin > 0 && limit < 0 && dispatcher && !Warm() && !RowOrder()) {
			// Warm gate: before deciding more rows, wait for the calls already out -- verdicts are coming, and the
			// model trains on them -- so the next slice is ordered by a model that knows this query's pass
			// rates. Nothing new is dispatched while waiting, so the wait is bounded by one round of calls, and
			// it costs nothing when they landed before the next slice was embedded. Not under row order: there
			// the consumer may stop early, and a round per slice would ask rows it never reads before it reads
			// any (20-row slices, ai_leaf_cold_slices = 0, DISTINCT ... LIMIT 5: 339 calls); the bounded
			// dispatch re-decides each row at submission anyway.
			const auto t0 = std::chrono::steady_clock::now();
			while (!Warm() && dispatcher->Outstanding() > 0) {
				WaitAndReap();
			}
			t_warm_gate += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		}
		if (AppendSlice(chunk, begin, begin + slice)) {
			limit_met = true;
			return row_result.size() - rows_before;
		}
		begin += slice;
		if (limit < 0) {
			slices_ingested++;
		}
		if (begin < count && Pump(limit_floor)) {
			limit_met = true;
			return row_result.size() - rows_before;
		}
	}
	return count;
}

bool AILeafRegionState::AppendSlice(DataChunk &chunk, idx_t begin, idx_t end) {
	const idx_t count = end - begin;
	const uint32_t first_row = NumericCast<uint32_t>(row_result.size());
	row_reps.resize(row_reps.size() + count * n);
	row_result.resize(row_result.size() + count, -2);
	if (!distinct_cols.empty()) {
		for (idx_t row = begin; row < end; row++) {
			row_dkey.push_back(DistinctKeyOf(chunk, row));
		}
	}
	// 1. Per-leaf dedup of every row; new reps are staged so their texts can be built in one pass.
	for (idx_t l = 0; l < n; l++) {
		auto &leaf = leaves[l];
		for (idx_t row = begin; row < end; row++) {
			string key; // the leaf's key columns, each NULL-flagged and length-prefixed (AIAppendKeyPart)
			for (const idx_t kc : leaf.key_cols) {
				AIAppendKeyPart(key, chunk.data[kc].GetValue(row));
			}
			auto it = leaf.dict.find(key);
			uint32_t rep;
			if (it != leaf.dict.end()) {
				rep = it->second;
			} else {
				rep = NumericCast<uint32_t>(leaf.reps.size());
				leaf.dict.emplace(std::move(key), rep);
				leaf.reps.emplace_back();
				if (leaf.stage.size() == STANDARD_VECTOR_SIZE) {
					FlushStage(l);
				}
				// vectors carry their own size: size the children BEFORE the writes (as AISQLMapChunk::StageRow does)
				const idx_t at = leaf.stage.size();
				leaf.stage.SetChildCardinality(at + 1);
				for (idx_t col = 0; col < chunk.ColumnCount(); col++) {
					leaf.stage.data[col].SetValue(at, chunk.data[col].GetValue(row));
				}
				leaf.stage_reps.push_back(rep);
			}
			row_reps[(first_row + row - begin) * n + l] = rep;
		}
	}
	// 2. Texts + predictions for this slice's new reps (one batched embed per leaf).
	for (idx_t l = 0; l < n; l++) {
		FlushStage(l);
	}
	// 3. Each new row chooses its first leaf (or is already decided by verdicts landed earlier).
	{
		vector<uint32_t> new_rows(count);
		for (idx_t row = 0; row < count; row++) {
			new_rows[row] = first_row + NumericCast<uint32_t>(row);
		}
		RefreshStalePredictions(new_rows.data(), new_rows.size());
	}
	for (idx_t row = 0; row < count; row++) {
		DecideRow(first_row + NumericCast<uint32_t>(row));
		if (LimitMet()) {
			return true;
		}
	}
	return false;
}

double AILeafRegionState::ReuseHintFor(uint32_t row, idx_t next) {
	if (lead_key[next].empty()) {
		return -1.0;
	}
	bool sibling = false;
	vector<char> shares(n, 0);
	vector<AITriState> values(n, AITriState::TRI_UNKNOWN);
	vector<double> p_hint(n), cost(n);
	for (idx_t l = 0; l < n; l++) {
		auto &leaf_l = leaves[l];
		const uint32_t rid = row_reps[row * n + l];
		auto &rep = leaf_l.reps[rid];
		if (rep.state == 3 && rep.valid) {
			values[l] = rep.verdict ? AITriState::TRI_TRUE : AITriState::TRI_FALSE;
		}
		cost[l] = (rep.state == 3 || !rep.valid || l == next) ? 1e30 : rep.cost;
		sibling |= l != next && lead_key[l] == lead_key[next];
		shares[l] = l != next && lead_key[l] == lead_key[next] && values[l] == AITriState::TRI_UNKNOWN ? 1 : 0;
		// this query's observed pass rate, shrunk toward the prediction; a test knob pins it
		double pinned = 0.0;
		const bool knob = rid < leaf_l.texts.prompt.size() && AIDebugSelectivityKnob(leaf_l.texts.prompt[rid], pinned);
		p_hint[l] = knob ? pinned
		                 : (static_cast<double>(observed_true[l]) + PASS_RATE_PRIOR * rep.p) /
		                       (static_cast<double>(observed_n[l]) + PASS_RATE_PRIOR);
	}
	if (!sibling) {
		return -1.0; // no other leaf of this node leads with the span: the reuse, if any, is elsewhere
	}
	if (values[next] != AITriState::TRI_UNKNOWN) {
		return 0.0;
	}
	return AIFilterTreeExpectedSharedReads(*tree, values, p_hint, cost, next, shares);
}

void AILeafRegionState::RefreshPrediction(Leaf &leaf, uint32_t rep_id) {
	auto &rep = leaf.reps[rep_id];
	const uint64_t step = AISelectivityTrainSteps();
	if (rep.p_step == step || !rep.valid) {
		return;
	}
	const auto t0 = std::chrono::steady_clock::now();
	rep.p = AILeafPredictFeature(rep.feat);
	AIDebugSelectivityKnob(leaf.texts.prompt[rep_id], rep.p); // test knob: a pinned prediction
	t_refresh += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	refreshes++;
	rep.p_step = step;
}

void AILeafRegionState::RefreshStalePredictions(const uint32_t *rows, idx_t count) {
	if (n <= 1 || count == 0) {
		return;
	}
	const uint64_t step = AISelectivityTrainSteps();
	vector<const vector<float> *> feats;
	vector<std::pair<idx_t, uint32_t>> which;
	for (idx_t r = 0; r < count; r++) {
		const uint32_t row = rows[r];
		if (row_result[row] != -2) {
			continue;
		}
		for (idx_t l = 0; l < n; l++) {
			const uint32_t rep_id = row_reps[row * n + l];
			auto &rep = leaves[l].reps[rep_id];
			if (rep.state == 3 || !rep.valid || rep.feat.empty() || rep.p_step == step) {
				continue;
			}
			rep.p_step = step; // claimed: listed once even if several of the rows share it
			which.emplace_back(l, rep_id);
			feats.push_back(&rep.feat);
		}
	}
	if (which.empty()) {
		return;
	}
	const auto t0 = std::chrono::steady_clock::now();
	// One pass per leaf: a leaf's reps share the predicate half of their feature (see AILeafPredictFeatures).
	for (idx_t l = 0; l < n; l++) {
		vector<const vector<float> *> leaf_feats;
		vector<idx_t> slots;
		for (idx_t k = 0; k < which.size(); k++) {
			if (which[k].first == l) {
				leaf_feats.push_back(feats[k]);
				slots.push_back(k);
			}
		}
		if (leaf_feats.empty()) {
			continue;
		}
		vector<double> p;
		AILeafPredictFeatures(leaf_feats, p);
		for (idx_t k = 0; k < slots.size(); k++) {
			leaves[l].reps[which[slots[k]].second].p = p[k];
		}
	}
	refreshes += which.size();
	t_refresh += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Tree-evaluate a row over its reps' verdicts; finish it, or register it on its next leaf's rep.
void AILeafRegionState::DecideRow(uint32_t row) {
	const auto t0 = std::chrono::steady_clock::now();
	struct Timer { // inclusive of the JIT refreshes it triggers
		double &acc;
		std::chrono::steady_clock::time_point t0;
		~Timer() {
			acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		}
	} timer {t_decide, t0};
	if (limit >= 0 && !distinct_cols.empty()) {
		// LIMIT through a DISTINCT: an EARLIER row has brought this row's tuple into the answer already, so its
		// own verdict can add nothing -- neither to the k distinct tuples wanted nor to the DISTINCT's output.
		// (A tuple that passed on a later row leaves this one to be asked: its answer decides where in the
		// input order the tuple first passes, and with that which k tuples are the first.)
		const auto first = key_first_pass.find(row_dkey[row]);
		if (first != key_first_pass.end() && first->second < row) {
			row_result[row] = 0;
			row_decisions++;
			if (LimitByRow()) {
				AdvanceLimitFrontier();
			}
			return;
		}
	}
	vector<AITriState> values(n, AITriState::TRI_UNKNOWN);
	vector<double> p(n), cost(n);
	bool any_open = false;
	for (idx_t l = 0; l < n; l++) {
		auto &rep = leaves[l].reps[row_reps[row * n + l]];
		if (rep.state != 3 && rep.valid) {
			RefreshPrediction(leaves[l], row_reps[row * n + l]); // JIT: the model may have learned since
		}
		if (rep.state == 3 && rep.valid) {
			values[l] = rep.verdict ? AITriState::TRI_TRUE : AITriState::TRI_FALSE;
		}
		p[l] = OrderingP(l, rep.p);
		// A leaf already asked, or one that can never answer (NULL prompt), is not a candidate. The cost of
		// asking a leaf FOR THIS ROW is its call cost amortized over the rows its rep serves: above a join
		// the small side's rep is shared by every row of the big side, so it is the cheap question even when
		// the model is cold (fan-out 1 on a single table: plain cost, exactly the per-row batch's choice).
		const bool open = rep.state != 3 && rep.valid;
		const double fanout = MaxValue<double>(1.0, double(row_result.size()) / double(leaves[l].reps.size()));
		cost[l] = open ? rep.cost / fanout : 1e30;
		// A rep already pending or in flight will be answered anyway: waiting on it costs this row no call.
		// Verdicts land one by one, so a row is often re-decided while its other leaf is still in flight;
		// without this it could open a third leaf that the in-flight answer would have made unnecessary.
		if (open && (rep.state == 1 || rep.state == 2)) {
			cost[l] *= 1e-6;
		}
		any_open |= open;
	}
	const AITriState v = AIFilterTreeEval(*tree, values);
	if (v != AITriState::TRI_UNKNOWN || !any_open) {
		row_result[row] = static_cast<int8_t>(v == AITriState::TRI_TRUE ? 1 : (v == AITriState::TRI_FALSE ? 0 : -1));
		row_decisions++;
		if (v == AITriState::TRI_TRUE) {
			passed++;
			if (!distinct_cols.empty()) {
				passed_keys.insert(row_dkey[row]);
				const auto first = key_first_pass.find(row_dkey[row]);
				if (first == key_first_pass.end()) {
					key_first_pass.emplace(row_dkey[row], row);
				} else if (row < first->second) {
					first->second = row;
				}
			}
			if (LimitByRow() && LimitTrace()) {
				fprintf(stderr, "[limit] %.3fs row %u passes: %lld of %lld\n", TraceSeconds(), row, (long long)passed,
				        (long long)limit);
			}
		}
		if (LimitByRow()) {
			AdvanceLimitFrontier();
		}
		return;
	}
	idx_t next = AIFilterTreeChooseNextLeaf(*tree, values, p, cost);
	if (next >= n || cost[next] >= 1e29) {
		next = n; // the DP declined: take the cheapest open leaf
		for (idx_t l = 0; l < n; l++) {
			if (cost[l] < 1e29 && (next == n || cost[l] < cost[next])) {
				next = l;
			}
		}
	}
	auto &leaf = leaves[next];
	const uint32_t rep_id = row_reps[row * n + next];
	auto &rep = leaf.reps[rep_id];
	rep.waiters.push_back(row);
	// prefix-cache write hint: remembered by row, computed at dispatch (see ReuseHintFor)
	if (has_partner[next] && rep.state == 0 && !rep.has_hint_row) {
		rep.hint_row = row;
		rep.has_hint_row = true;
	}
	if (rep.state == 0) {
		rep.state = 1;
		leaf.pending.push_back(rep_id);
		if (ServeByRow()) {
			row_queue.emplace(row, NumericCast<uint32_t>(next), rep_id);
			rep.queue_row = row;
		}
	} else if (rep.state == 1 && row < rep.queue_row && LimitByRow()) {
		// A pending rep that an EARLIER row now waits on (a row re-decided away from the leaf it had chosen):
		// the queue serves the rows in order by the row each entry names, so the rep gets an entry at this row's
		// place; the one it had is passed over when its turn comes. Left where a later row queued it, the rep
		// stood behind the calls of later rows, and once k of THOSE rows had passed the dispatch held everything
		// from there on: the earlier row was never asked, the decided prefix never reached it, and the region
		// handed on passers from behind it (WHERE p(a) OR p(b) LIMIT 1 returned the fourth row, which passes,
		// where the first one passes too).
		row_queue.emplace(row, NumericCast<uint32_t>(next), rep_id);
		rep.queue_row = row;
	}
}

uint32_t AILeafRegionState::DistinctKeyOf(DataChunk &chunk, idx_t row) {
	// The tuple's identity under SQL equality, as the DISTINCT above will see it (AIDistinctTuples): -0.0 and
	// 0.0, '30 days' and '1 month' are one tuple, and two different values are two tuples whatever their hash.
	// Told apart by their text, equal values over-counted the distinct passers and the early stop left the
	// DISTINCT short of k rows; known by their hash alone, 1 and 2^64 as HUGEINT were one tuple, and the later
	// row, taken for a tuple already in the answer, was never asked and was missing from it.
	vector<Value> tuple;
	tuple.reserve(distinct_cols.size());
	for (const idx_t c : distinct_cols) {
		tuple.push_back(chunk.data[c].GetValue(row));
	}
	return dtuples.IdOf(std::move(tuple));
}

void AILeafRegionState::MergePassedKeys(AIDistinctTuples &out) const {
	// served by row and met: the tuples of the answer (the rows before the cut), as Results hands them on
	for (const uint32_t id : limit_cut != DConstants::INVALID_INDEX ? prefix_keys : passed_keys) {
		out.IdOf(dtuples.Tuple(id));
	}
}

void AILeafRegionState::AdvanceLimitFrontier() {
	while (limit_cut == DConstants::INVALID_INDEX && limit_frontier < row_result.size() &&
	       row_result[limit_frontier] != -2) {
		if (row_result[limit_frontier] == 1 &&
		    (distinct_cols.empty() || prefix_keys.insert(row_dkey[limit_frontier]).second)) {
			limit_counted++;
		}
		limit_frontier++;
		if (limit_counted >= limit) {
			limit_cut = limit_frontier;
			if (LimitTrace()) {
				fprintf(stderr, "[limit] %.3fs met: rows 0 to %llu are decided and hold the %lld wanted\n",
				        TraceSeconds(), (unsigned long long)(limit_cut - 1), (long long)limit);
			}
		}
	}
}

double AILeafRegionState::OrderingP(idx_t l, double p_mlp) const {
	return AILeafOrderingP(p_mlp, observed_true[l], observed_n[l], sum_logit_pask[l]);
}

void AILeafRegionState::ApplyVerdict(idx_t l, uint32_t rep_id, bool value, bool valid) {
	auto &rep = leaves[l].reps[rep_id];
	rep.state = 3;
	rep.valid = rep.valid && valid;
	rep.verdict = value ? 1 : 0;
	landed[l]++;
	if (rep.async_inflight) {
		rep.async_inflight = false;
		async_inflight[l]--;
	}
	rep.expect = 0.0;
	for (idx_t i = 0; i < inflight_reps.size(); i++) {
		if (inflight_reps[i].first == l && inflight_reps[i].second == rep_id) {
			inflight_reps[i] = inflight_reps.back();
			inflight_reps.pop_back();
			break;
		}
	}
	if (valid) {
		observed_n[l]++;
		observed_true[l] += value ? 1 : 0;
		sum_logit_pask[l] += AILeafLogit(rep.p_asked);
	}
}

bool AILeafRegionState::RowOrder() const {
	return under_limit && n >= 2 && limit < 0 && AIConfig::Get().leaf_lookahead > 0;
}

//! LimitByRow's gate: a row that may not be needed waits while the calls in flight for the rows before it are
//! expected to bring `margin` times the passers still missing. A margin of 1 waits as soon as the expectation
//! covers the need, which is the fewest calls, and then an unlucky draw costs one more round trip. Three things
//! call for more than 1, and the margin is the largest:
//!   - before the region's first answer nothing is known about the pass rates, and the estimate of one pass in
//!     two per predicate is a placeholder: LIMIT_MARGIN_COLD (10). For one predicate that opens 20 rows per row
//!     wanted, which leaves about one chance in twenty of a second round trip if every pass rate were equally
//!     likely (the passers among m rows are then uniform on 0..m: fewer than k with probability k / (m + 1));
//!   - once answers are in, the estimates still rest on few of them: LIMIT_MARGIN_START (2), falling to 1 over
//!     the region's first LIMIT_MARGIN_ANSWERS (10) answers;
//!   - luck, which weighs most when few rows are missing: 1 + 0.5 / sqrt(rows missing), so 1.5 for the last
//!     row, 1.25 with four missing, 1.1 with twenty-five. This one never fades: every query ends with one row
//!     missing, and the gate only acts once the need is small against the pool. The weight was 1 until
//!     2026-12-03 (2 for the last row): measured then on the recorded answers of 64 predicates of the five
//!     benchmarks, each in six row orders under LIMIT 1, 3, 5, 10 and 20 (the 1,758 of those 1,920 queries
//!     whose predicate has that many passers; aisql-bench/_distlimit_20261203/policy_grid.py, a model that asks
//!     the engine's calls), half the weight asks 1.3 % fewer calls and none 3.2 % fewer at the same mean statement
//!     time; with none, 6 % of the queries end more than a tenth later (and 8 % a tenth sooner), with half 3 %.
//!     Under ten other conditions (response times unrelated to the answer, a cache answering most calls at
//!     once, long inputs, stalled calls, even response times, passers early or late in the input, 4 and 64
//!     slots: stress_grid.py) half the weight costs 0.9 % of the time at worst. Where the margin starts
//!     (2, 1.5 or 1) changes nothing: the first round fills the pool before any answer.
//! Measured on the mock (aisql-bench/_limit_20261202/cold_start.py: one predicate at 5 / 20 / 50 / 90 % and six
//! pairs of predicates, LIMIT 1 / 2 / 5 / 20, 20 slots, answers of 30 to 90 ms, 20 draws each, runs paired by
//! draw). One predicate, calls / statement ms / share of runs more than half an answer slower than the scalar
//! call in the filter this replaces: that filter 68.2 / 272; no gate 68.2 / 269 / 0 %; a cold margin of 2
//! 60.0 / 271 / 22 %; of 5 62.2 / 258 / 9 %; of 10 63.7 / 252 / 4 %. On 64 slots the cold margin of 10 is as
//! fast as filling the pool and asks half the calls at LIMIT 1 and 2. Two predicates: no gate 86.9 calls / 335 ms,
//! this rule 77.5 / 325. (All of that with the luck term at weight 1, as it was when the cold margin was chosen.
//! With the present weight the same grid reads: one predicate 63.1 calls / 243 ms against that filter's 68.2 /
//! 261 in the same run; two predicates 75.2 / 309 against 87.0 / 321 with no gate.)
//! The statement time counts, not the time the k-th row is known: the region waits for every call in flight
//! when it stops, so a call sent just before the last answer costs a round trip of its own.
//! AI_LIMIT_NEED = m overrides the rule with a fixed margin for experiments (0 = no gate, every slot stays busy).
static constexpr double LIMIT_MARGIN_COLD = 10.0;
static constexpr double LIMIT_MARGIN_START = 2.0;
static constexpr double LIMIT_MARGIN_ANSWERS = 10.0;
static constexpr double LIMIT_MARGIN_LUCK = 0.5;
static double LimitNeedMargin(double missing, double answers) {
	static const double fixed = [] {
		const char *env = std::getenv("AI_LIMIT_NEED");
		return env ? std::atof(env) : -1.0;
	}();
	if (fixed >= 0.0) {
		return fixed;
	}
	// For experiments: AI_LIMIT_START = the margin after the first answer, falling to 1 over the next ones
	// (default 2); AI_LIMIT_LUCK = the weight of luck, c in 1 + c / sqrt(missing) (default 0.5, 0 = none).
	static const double start = [] {
		const char *env = std::getenv("AI_LIMIT_START");
		return env ? MaxValue<double>(std::atof(env), 1.0) : LIMIT_MARGIN_START;
	}();
	static const double floor_c = [] {
		const char *env = std::getenv("AI_LIMIT_LUCK");
		return env ? MaxValue<double>(std::atof(env), 0.0) : LIMIT_MARGIN_LUCK;
	}();
	const double learning = answers == 0.0
	                            ? LIMIT_MARGIN_COLD
	                            : MaxValue<double>(1.0, start - (start - 1.0) * answers / LIMIT_MARGIN_ANSWERS);
	const double luck = 1.0 + floor_c / std::sqrt(MaxValue<double>(missing, 1.0));
	return MaxValue<double>(learning, luck);
}

//! A slow call counts as a passer (a region of one plain ai_filter): a call that has been running for more than
//! LIMIT_SLOW_FROM and at most LIMIT_SLOW_UPTO times the median response time of the latest answers (five at
//! least) has its rows taken off the count of rows missing, and with nothing missing beyond such calls the rows
//! after them wait.
//! Why: a model that reasons before it answers reasons longer before it affirms. In the recorded answers of
//! the benchmarks the response time follows the completion tokens (correlation 0.85 to 0.93), the slowest
//! tenth of the answers is true twice as often as the rest, and where few rows pass the true ones take twice
//! as long (SWAN 2.0 superhero-18: 200 completion tokens against 55). The row that completes a LIMIT is
//! therefore often the slow call in flight, and every row sent while it is out is asked for nothing. Measured
//! on the engine, SWAN 2.0's eight DISTINCT + LIMIT questions at the recorded pace: this rule alone 468 calls
//! in 50.3 s where the gate without it asked 494 in 52.9 s (superhero-27 75 for 90, superhero-18 109 for 121);
//! with the luck term halved as well, 453 in 50.8 s.
//! Why bounded: without the upper factor a call counts for as long as it is out, and wherever slow answers are
//! common for reasons of their own -- a cache that answers most calls at once (the median is then the
//! cache's), long inputs, stalled calls -- the pool shrinks to the rows missing: 30 %, 16 % and 12 % more
//! statement time in a model of those three (aisql-bench/_distlimit_20261203/stress_grid.py). So a call counts
//! for one median at most (from 1.5 to 2.5), and rows are held back on slow calls for LIMIT_SLOW_HOLD medians
//! at a stretch at most: after that the calls behind the hold count no more, so that slow calls following one
//! another cannot keep the pool shut. When either time runs out the region looks at the held rows again,
//! answer or no answer (late_until). With both bounds the model's worst case is 3 % (long inputs), and the
//! benchmark's questions ask the same calls, their slow passers landing inside 2.5 medians.
//! Three more limits keep the rule to what it was measured for. It applies to a region of one plain ai_filter
//! (SlowRule): a negated or wrapped call, or a comparison of a classification or a score, passes on another
//! answer than "true". The rows a slow call would bring are what counts -- several where one text serves
//! several rows, distinct tuples not yet in the answer under a DISTINCT. And the response time is the worker's
//! (AIAsyncDispatcher::Landed::seconds, Running): the wait for a free worker is no part of it; the wait for
//! the process-wide chat gate still is, when several operators share the gate.
//! For experiments: AI_LIMIT_SLOW = the lower factor (0 = the rule off), AI_LIMIT_SLOW_UPTO = the upper one
//! (0 = no upper bound; below the lower factor it is taken as the lower factor, an empty window).
static constexpr double LIMIT_SLOW_FROM = 1.5;
static constexpr double LIMIT_SLOW_UPTO = 2.5;
static constexpr double LIMIT_SLOW_HOLD = 1.5;
static constexpr idx_t LIMIT_SLOW_ANSWERS = 5;   //! answers before a median is believed
static constexpr idx_t LIMIT_SLOW_HISTORY = 255; //! the latest answers the median is taken over
static double LimitSlowFactor() {
	static const double factor = [] {
		const char *env = std::getenv("AI_LIMIT_SLOW");
		return env ? std::atof(env) : LIMIT_SLOW_FROM;
	}();
	return factor;
}
static double LimitSlowUpto() {
	static const double factor = [] {
		const char *env = std::getenv("AI_LIMIT_SLOW_UPTO");
		return env ? std::atof(env) : LIMIT_SLOW_UPTO;
	}();
	return factor;
}

bool AILeafRegionState::SlowRule() const {
	if (slow_rule < 0) {
		slow_rule = n == 1 && tree && tree->type == AIFilterTreeType::LEAF && evaluator->PlainFilter(0) ? 1 : 0;
	}
	return slow_rule == 1;
}

void AILeafRegionState::RecordAnswerTime(double seconds) {
	if (answer_times.size() < LIMIT_SLOW_HISTORY) {
		answer_times.push_back(seconds);
	} else {
		answer_times[answer_count % LIMIT_SLOW_HISTORY] = seconds;
	}
	answer_count++;
}

void AILeafRegionState::LateBefore(uint32_t row, const std::unordered_map<idx_t, double> &ages, double &late,
                                   double &late_expect, double &until) {
	late = 0.0;
	late_expect = 0.0;
	until = -1.0;
	const double factor = LimitSlowFactor();
	if (factor <= 0.0 || ages.empty() || answer_count < LIMIT_SLOW_ANSWERS || !SlowRule()) {
		return;
	}
	if (answer_median_of != answer_count) {
		vector<double> times = answer_times; // LIMIT_SLOW_HISTORY values at most
		const auto mid = times.begin() + NumericCast<int64_t>(times.size() / 2);
		std::nth_element(times.begin(), mid, times.end());
		answer_median = *mid;
		answer_median_of = answer_count;
	}
	const double limit_age = factor * answer_median;
	const double upto = LimitSlowUpto();
	const double top_age =
	    upto > 0.0 ? MaxValue<double>(upto, factor) * answer_median : std::numeric_limits<double>::infinity();
	const double now = TraceSeconds();
	// A hold on slow calls has lasted its median: the calls behind it have had their time and count no more.
	const double hold_end = late_hold_since < 0.0 ? -1.0 : late_hold_since + LIMIT_SLOW_HOLD * answer_median;
	const bool spent = hold_end >= 0.0 && now > hold_end;
	std::unordered_set<uint32_t> tuples; // under a DISTINCT: the tuples the slow calls would add
	for (auto &entry : inflight_reps) {
		auto &rep = leaves[entry.first].reps[entry.second];
		if (rep.first_row >= row || rep.late_spent) {
			continue;
		}
		const auto running = ages.find((static_cast<idx_t>(entry.first) << 32) | entry.second);
		if (running == ages.end()) {
			continue; // not picked up by a worker yet: no response time to speak of
		}
		const double age = running->second;
		if (age <= limit_age || age > top_age) {
			continue;
		}
		if (spent) {
			rep.late_spent = true;
			continue;
		}
		// the rows before `row` that pass if this call answers true
		double brings = 0.0;
		for (const auto waiter : rep.waiters) {
			if (waiter >= row) {
				continue;
			}
			if (distinct_cols.empty()) {
				brings += 1.0;
			} else if (passed_keys.count(row_dkey[waiter]) == 0 && tuples.insert(row_dkey[waiter]).second) {
				brings += 1.0;
			}
		}
		if (brings <= 0.0) {
			continue; // nothing it could add: its tuples are in the answer already
		}
		late += brings;
		late_expect += rep.expect;
		const double ends = now + (top_age - age);
		if (upto > 0.0 && (until < 0.0 || ends < until)) {
			until = ends;
		}
	}
	if (late > 0.0) {
		// the hold itself ends a median after it began (it begins now if nothing is held yet)
		const double cap = (late_hold_since < 0.0 ? now : late_hold_since) + LIMIT_SLOW_HOLD * answer_median;
		if (until < 0.0 || cap < until) {
			until = cap;
		}
	}
}

double AILeafRegionState::ExpectBefore(uint32_t row) const {
	double expect = 0.0;
	for (auto &entry : inflight_reps) {
		auto &rep = leaves[entry.first].reps[entry.second];
		if (rep.first_row < row) {
			expect += rep.expect;
		}
	}
	return expect;
}

bool AILeafRegionState::ServesLimitByRow(const BoundFunctionExpression &eval_call, bool above_join) {
	const idx_t leaf_count = AILeafCount(eval_call);
	if (AIConfig::Get().leaf_lookahead == 0) {
		return false; // ai_leaf_lookahead = 0 keeps the waves
	}
	if (!above_join) {
		return true; // one table: by row, for one predicate as for several
	}
	// Above a join with a predicate on each of two tables the waves stay. Asked leaf by leaf over a window of
	// rows, the one-table predicates are answered for several rows of BOTH tables before any pair is, so each of
	// their answers serves many pairs; row by row the region walks one row of the first table through the whole
	// second one (200 x 200 with a predicate on each table and one on the pair, LIMIT 20, one slot: 120 calls in
	// waves, 172 by row). With predicates on the pair only, or on one table and the pair, the row order wins.
	vector<vector<idx_t>> keys;
	for (idx_t l = 0; l < leaf_count; l++) {
		keys.push_back(AILeafKeyCols(eval_call, l));
	}
	auto holds = [&](idx_t big, idx_t small) {
		for (const idx_t col : keys[small]) {
			if (std::find(keys[big].begin(), keys[big].end(), col) == keys[big].end()) {
				return false;
			}
		}
		return true;
	};
	for (idx_t a = 0; a < leaf_count; a++) {
		for (idx_t b = a + 1; b < leaf_count; b++) {
			if (!holds(a, b) && !holds(b, a)) {
				return false; // two leaves read column sets neither of which holds the other
			}
		}
	}
	return true;
}

bool AILeafRegionState::LimitByRow() const {
	if (limit < 0) {
		return false;
	}
	if (limit_by_row < 0) {
		// an ordered LIMIT has one answer, the first k passers in input order: by row, whatever the shape and
		// whatever ai_leaf_lookahead says now (the planner asks for it only while that setting is on)
		limit_by_row = limit_in_order || ServesLimitByRow(call, above_join) ? 1 : 0;
	}
	return limit_by_row == 1;
}

bool AILeafRegionState::LimitTrace() const {
	return AIConfig::Get().debug_log.find("limit") != string::npos;
}

double AILeafRegionState::RowPassEstimate(uint32_t row) const {
	vector<double> p_true(n);
	for (idx_t l = 0; l < n; l++) {
		auto &rep = leaves[l].reps[row_reps[row * n + l]];
		if (rep.state == 3) {
			p_true[l] = rep.valid && rep.verdict ? 1.0 : 0.0;
		} else if (!rep.valid) {
			p_true[l] = 0.0;
		} else {
			// Where the model has something to say about the row (a feature and a training step behind it), its
			// estimate, set to this query's level. Otherwise -- a region of one leaf carries no features, and
			// no model is trained before the first answers -- the leaf's own pass rate so far, with one pass
			// and one fail added (one pass in two before any answer, which LimitNeedMargin treats as the
			// placeholder it is): the count of passers the gate expects rests on rates, not on which row is which.
			double pinned = 0.0;
			const uint32_t rep_id = row_reps[row * n + l];
			if (rep_id < leaves[l].texts.prompt.size() &&
			    AIDebugSelectivityKnob(leaves[l].texts.prompt[rep_id], pinned)) {
				p_true[l] = pinned; // test knob
			} else if (rep.feat.empty() || AISelectivityTrainSteps() == 0) {
				p_true[l] = (static_cast<double>(observed_true[l]) + 1.0) / (static_cast<double>(observed_n[l]) + 2.0);
			} else {
				p_true[l] = OrderingP(l, rep.p);
			}
		}
	}
	return AIFilterTreeEstimateSelectivity(*tree, p_true);
}

bool AILeafRegionState::Warm() const {
	if (n < 2) {
		return true; // nothing to order
	}
	const idx_t cold_slices = AIConfig::Get().leaf_cold_slices;
	// Under an un-pushed LIMIT the bound applies only with the row order: served leaf by leaf, a region warmed
	// early runs ahead of its consumer (it asks the first leaf of new rows while rows that already passed wait
	// for their second), so without the row order it keeps the cold gate.
	if (cold_slices > 0 && (!under_limit || RowOrder()) && slices_ingested >= cold_slices) {
		return true; // bounded cold phase: a rarely asked leaf would otherwise gate every slice
	}
	if (AISelectivityTrainSteps() == 0) {
		return false;
	}
	for (idx_t l = 0; l < n; l++) {
		if (landed[l] < GateLabels()) {
			return false;
		}
	}
	return true;
}

void AILeafRegionState::SubmitRep(idx_t l, uint32_t rep_id) {
	auto &leaf = leaves[l];
	auto &rep = leaf.reps[rep_id];
	rep.state = 2;
	rep.p_asked = rep.p; // the estimate this rep is asked at: the calibration's reference (as the batch path)
	if (!dispatcher) {
		dispatcher = make_uniq<AIAsyncDispatcher>(AIConfig::Get().max_concurrency);
	}
	if (dispatched == 0) {
		t_first_call = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
		rows_at_first_call = row_result.size();
	}
	dispatched++;
	rep.async_inflight = true;
	async_inflight[l]++;
	if (LimitByRow()) {
		rep.expect = 0.0;
		rep.late_spent = false;
		late_hold_since = -1.0; // a call goes out: whatever was held back on slow calls is no longer
		rep.first_row = rep.waiters.empty() ? 0 : *std::min_element(rep.waiters.begin(), rep.waiters.end());
		if (distinct_cols.empty()) {
			for (const auto row : rep.waiters) {
				rep.expect += RowPassEstimate(row);
			}
		} else {
			// distinct tuples are what is counted: each tuple behind this call once, at its best row's chance
			std::unordered_map<uint32_t, double> best;
			for (const auto row : rep.waiters) {
				if (passed_keys.count(row_dkey[row])) {
					continue;
				}
				auto &chance = best[row_dkey[row]];
				chance = MaxValue<double>(chance, RowPassEstimate(row));
			}
			for (auto &entry : best) {
				rep.expect += entry.second;
			}
		}
		inflight_reps.emplace_back(l, rep_id);
	}
	if (rep.has_hint_row) {
		rep.reuse_hint = ReuseHintFor(rep.hint_row, l); // on the verdicts observed by now
	}
	const AILeafUnitEvaluator &eval = *evaluator;
	ClientContext &ctx = context;
	const string &qt = query_text;
	dispatcher->Submit((static_cast<idx_t>(l) << 32) | rep_id,
	                   [&eval, &ctx, &qt, l, prompt = leaf.texts.prompt[rep_id], pred = leaf.texts.pred_text[rep_id],
	                    feat = rep.feat, hint = rep.reuse_hint, lead = leaf.texts.lead_span[rep_id],
	                    head = leaf.texts.head, head_reads = static_cast<double>(leaf.reps.size()) - 1.0]() {
		                   return eval.Evaluate(ctx, l, prompt, pred, feat, qt, hint, &lead, &head, head_reads);
	                   });
}

// SET ai_leaf_lookahead = k: keep at most k x ai_concurrency calls outstanding, and re-decide the rows behind a
// pending rep just before it is submitted, so a row's next leaf is chosen with the estimates of the moment it
// is asked, not of the moment it was queued. Round-robin over the leaves as below. Afterwards either something
// is outstanding or nothing is pending (Finish and DecideThrough rely on it). A rep is re-decided at most once
// per call, so the loop cannot cycle.
void AILeafRegionState::DispatchBounded(idx_t cap) {
	const uint32_t gen = ++dispatch_gen;
	vector<idx_t> head(n, 0);
	auto outstanding = [&]() {
		return dispatcher ? dispatcher->Outstanding() : idx_t(0);
	};
	// As in DispatchPending: a leaf whose reps carry a prefix-cache write hint keeps one concurrency-wide batch
	// in flight until it has that many verdicts, so its hints are computed on observed pass rates.
	const idx_t hint_batch = MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1);
	auto hint_capped = [&](idx_t l) {
		return has_partner[l] && observed_n[l] < hint_batch && async_inflight[l] >= hint_batch;
	};
	// Row order (an un-pushed LIMIT above): the earliest pending row of all leaves takes the slot. Every pending
	// rep is in row_queue, so the leaf-by-leaf loop below finds nothing left to submit except what a hint cap
	// holds back.
	const bool row_order = ServeByRow();
	const bool by_limit = LimitByRow();
	need_gated = false;
	late_until = -1.0;
	// the calls a worker is running, and for how long (LateBefore): once per pass
	std::unordered_map<idx_t, double> ages;
	if (by_limit && dispatcher && SlowRule() && LimitSlowFactor() > 0.0) {
		vector<std::pair<idx_t, double>> running;
		dispatcher->Running(running);
		for (auto &entry : running) {
			ages.emplace(entry.first, entry.second);
		}
	}
	double answers = 0.0; // valid answers this region has seen: what its estimates rest on
	for (idx_t k = 0; k < n; k++) {
		answers += static_cast<double>(observed_n[k]);
	}
	// LimitByRow: the rows before `scan`, counted on from the decided prefix: `known` of them pass (distinct
	// tuples under a DISTINCT, the prefix's included) and `open_rows` are undecided.
	idx_t scan = limit_frontier;
	int64_t known = limit_counted;
	idx_t open_rows = 0;
	idx_t scan_decisions = row_decisions;
	std::unordered_set<uint32_t> scan_keys;
	auto count_to = [&](idx_t row) {
		if (row < scan || scan_decisions != row_decisions) {
			// an earlier row than the last one looked at, or a row was decided meanwhile: count again
			scan = limit_frontier;
			known = limit_counted;
			open_rows = 0;
			scan_decisions = row_decisions;
			scan_keys.clear();
		}
		for (; scan < row; scan++) {
			const int8_t res = row_result[scan];
			if (res == -2) {
				open_rows++;
			} else if (res == 1 && (distinct_cols.empty() || (prefix_keys.count(row_dkey[scan]) == 0 &&
			                                                  scan_keys.insert(row_dkey[scan]).second))) {
				known++;
			}
		}
	};
	if (row_order) {
		vector<RowPending> capped; // of a leaf that may not submit now (hint_capped): put back afterwards
		while (outstanding() < cap && !row_queue.empty()) {
			if (by_limit && LimitMet()) {
				break; // a row re-decided below just completed the answer: nothing more is needed
			}
			const RowPending top = row_queue.top();
			row_queue.pop();
			const idx_t l = std::get<1>(top);
			const uint32_t rep_id = std::get<2>(top);
			auto &rep = leaves[l].reps[rep_id];
			if (rep.state != 1) {
				continue; // a stale entry: re-decided away, or already submitted
			}
			if (hint_capped(l)) {
				capped.push_back(top);
				continue;
			}
			if (rep.redecided != gen) {
				rep.redecided = gen;
				vector<uint32_t> rows = std::move(rep.waiters);
				rep.waiters.clear();
				rep.state = 0;
				rep.has_hint_row = false;
				RefreshStalePredictions(rows.data(), rows.size());
				for (const auto row : rows) {
					DecideRow(row); // may finish the row, move it, or choose this rep again (queued again)
				}
				if (rep.state != 1) {
					continue; // nobody chose it now
				}
				if (by_limit && LimitMet()) {
					break;
				}
			}
			if (by_limit) {
				// An entry names the row that queued its rep, and the tests below hold every later entry with the
				// one they hold. The rep's earliest waiter can be a later row by now (the row that queued it was
				// decided, or moved to another leaf): the rep then takes that row's place in the queue, and the
				// queue's next entry, which may be an earlier row's, is looked at first.
				const uint32_t earliest = *std::min_element(rep.waiters.begin(), rep.waiters.end());
				if (earliest > std::get<0>(top)) {
					row_queue.emplace(earliest, NumericCast<uint32_t>(l), rep_id);
					rep.queue_row = earliest;
					continue;
				}
			}
			if (by_limit) {
				// The answer is the first k passers in input order, so what counts for a call is the rows BEFORE
				// its earliest row: `known` of them pass, `open_rows` are undecided.
				//   - k are known to pass: this row and every later one is no part of the answer, and is not
				//     asked. What is still needed is the answers in flight for the rows before the k-th.
				//   - fewer than k could pass even if every undecided one did: the row is needed whatever those
				//     answers are, and is asked now.
				//   - otherwise the row is needed only if the undecided rows before it bring too few passers,
				//     and it waits while the calls in flight for them are expected to bring the ones missing,
				//     times the margin (LimitNeedMargin).
				// Each test that holds a row holds every later row too (`known` and the expectation only grow
				// with the row), so the loop ends there. A held rep was re-decided in this pass and chosen
				// again, which queued it afresh: `top` is not put back.
				const uint32_t first = *std::min_element(rep.waiters.begin(), rep.waiters.end());
				count_to(first);
				if (known >= limit) {
					if (LimitTrace()) {
						fprintf(stderr,
						        "[limit] %.3fs hold   row %u leaf %llu and the rows after it: %lld passers are "
						        "known before it\n",
						        TraceSeconds(), first, (unsigned long long)l, (long long)known);
					}
					need_gated = true;
					break;
				}
				const double need = static_cast<double>(limit - known);
				// The calls out for long count as passers (LateBefore); with nothing missing beyond them the
				// row waits for their answers, for LIMIT_SLOW_HOLD medians at a stretch at most.
				double late = 0.0, late_expect = 0.0, until = -1.0;
				LateBefore(first, ages, late, late_expect, until);
				const double need_left = need - late;
				if (late > 0.0 && need_left <= 0.0) {
					late_until = until;
					if (late_hold_since < 0.0) {
						late_hold_since = TraceSeconds();
					}
					if (LimitTrace()) {
						fprintf(stderr,
						        "[limit] %.3fs hold   row %u leaf %llu and the rows after it: %.0f missing, %.0f "
						        "row(s) behind calls out for long count as passers\n",
						        TraceSeconds(), first, (unsigned long long)l, need, late);
					}
					need_gated = true;
					break;
				}
				if (static_cast<double>(open_rows) >= need) {
					const double before = ExpectBefore(first) - late_expect;
					const double margin = LimitNeedMargin(need_left, answers);
					if (margin > 0.0 && before >= need_left * margin) {
						if (LimitTrace()) {
							fprintf(stderr,
							        "[limit] %.3fs hold   row %u leaf %llu and the rows after it: %.2f expected in "
							        "flight >= %.2f (%.0f missing x %.2f)\n",
							        TraceSeconds(), first, (unsigned long long)l, before, need_left * margin, need_left,
							        margin);
						}
						need_gated = true;
						if (late > 0.0) {
							late_until = until; // slow calls counted: look again when the first stops counting
							if (late_hold_since < 0.0) {
								late_hold_since = TraceSeconds();
							}
						}
						break;
					}
				}
			}
			SubmitRep(l, rep_id);
			if (by_limit && LimitTrace()) {
				fprintf(stderr,
				        "[limit] %.3fs send   row %u leaf %llu, expected to bring %.2f (%lld known, %llu open "
				        "before it)\n",
				        TraceSeconds(), rep.first_row, (unsigned long long)l, rep.expect, (long long)known,
				        (unsigned long long)open_rows);
			}
		}
		for (const auto &entry : capped) {
			row_queue.push(entry);
		}
	}
	if (by_limit) {
		if (late_until < 0.0) {
			late_hold_since = -1.0; // nothing is held back on a slow call (any more)
		}
		// every pending rep is in row_queue; what stayed there is held back on purpose
		for (idx_t l = 0; l < n; l++) {
			auto &pending = leaves[l].pending;
			vector<uint32_t> keep;
			for (const auto rep_id : pending) {
				auto &rep = leaves[l].reps[rep_id];
				if (rep.state != 1 || rep.kept == gen) {
					continue;
				}
				rep.kept = gen;
				keep.push_back(rep_id);
			}
			pending.swap(keep);
		}
		return;
	}
	for (;;) {
		bool any = false;
		for (idx_t l = 0; l < n && outstanding() < cap; l++) {
			auto &leaf = leaves[l];
			while (head[l] < leaf.pending.size() && !hint_capped(l)) {
				const uint32_t rep_id = leaf.pending[head[l]++];
				auto &rep = leaf.reps[rep_id];
				if (rep.state != 1) {
					continue; // a stale entry: re-decided away, or already submitted
				}
				any = true;
				if (rep.redecided != gen) {
					rep.redecided = gen;
					vector<uint32_t> rows = std::move(rep.waiters);
					rep.waiters.clear();
					rep.state = 0;
					rep.has_hint_row = false; // its rows are re-decided: the write hint's row is chosen afresh
					RefreshStalePredictions(rows.data(), rows.size());
					for (const auto row : rows) {
						DecideRow(row); // may finish the row, move it, or choose this rep again (re-queued)
					}
					if (rep.state != 1) {
						break; // nobody chose it now
					}
				}
				SubmitRep(l, rep_id);
				break;
			}
		}
		if (!any || outstanding() >= cap) {
			break;
		}
	}
	for (idx_t l = 0; l < n; l++) {
		auto &pending = leaves[l].pending;
		vector<uint32_t> keep;
		for (idx_t i = head[l]; i < pending.size(); i++) {
			auto &rep = leaves[l].reps[pending[i]];
			if (rep.state != 1) {
				continue;
			}
			// the row order takes reps out of the middle of the list, so a rep that was re-decided away and
			// chosen again is named twice in it: keep it once
			if (row_order) {
				if (rep.kept == gen) {
					continue;
				}
				rep.kept = gen;
			}
			keep.push_back(pending[i]);
		}
		pending.swap(keep);
	}
}

void AILeafRegionState::DispatchPending(bool flush) {
	if (limit >= 0) {
		return;
	}
	// A region of one leaf has nothing to order, so it dispatches as before. Under an unpushed LIMIT (row order)
	// every dispatch is bounded, cold or warm: the cold path below submits a leaf's whole backlog and holds the
	// next leaf back until a concurrency-wide batch of it is pending, so it runs ahead of the consumer on the
	// first leaf while the rows that passed it wait for their second (DISTINCT ... LIMIT 5 with 500-row slices
	// and ai_leaf_cold_slices = 0: 619 calls, bounded 120). With the default single cold slice the region is
	// already warm at its first dispatch.
	const idx_t lookahead = AIConfig::Get().leaf_lookahead;
	if (lookahead > 0 && n >= 2 && (flush || Warm() || RowOrder())) {
		DispatchBounded(lookahead * MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1));
		return;
	}
	// Warm: every pending rep goes at once. Cold: a leaf's reps go once a concurrency-wide batch is pending, so
	// the first verdicts train the model before most rows are decided (agent_bench Q17 156 calls, not 237).
	const idx_t floor = (flush || Warm()) ? 1 : MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1);
	vector<char> ready(n, 0);
	for (idx_t l = 0; l < n; l++) {
		ready[l] = (!leaves[l].pending.empty() && leaves[l].pending.size() >= floor) ? 1 : 0;
		if (ready[l] && AIConfig::Get().debug_log.find("dispatch") != string::npos) {
			fprintf(stderr, "[dispatch] t=%.2f leaf=%llu n=%llu rows=%llu floor=%llu flush=%d out=%llu\n",
			        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(),
			        (unsigned long long)l, (unsigned long long)leaves[l].pending.size(),
			        (unsigned long long)row_result.size(), (unsigned long long)floor, (int)flush,
			        (unsigned long long)(dispatcher ? dispatcher->Outstanding() : 0));
		}
	}
	// A leaf whose reps carry a prefix-cache write hint goes out one concurrency-wide batch per pass until
	// it has that many verdicts: the hint is computed at submission from the pass rate observed so far, and
	// a whole backlog submitted cold would write every row on the model's neutral guess (measured: 80 rows,
	// a 10% leaf, 80 writes). The pool is that wide anyway, so the first batches lose nothing.
	const idx_t hint_batch = MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1);
	vector<idx_t> cap(n, DConstants::INVALID_INDEX);
	for (idx_t l = 0; l < n; l++) {
		if (ready[l] && has_partner[l] && observed_n[l] < hint_batch) {
			cap[l] = hint_batch > async_inflight[l] ? hint_batch - async_inflight[l] : 0; // the window left
		}
	}
	// Round-robin over the leaves, so a long backlog on one leaf does not queue another leaf's calls behind it.
	for (idx_t i = 0;; i++) {
		bool any = false;
		for (idx_t l = 0; l < n; l++) {
			auto &leaf = leaves[l];
			if (!ready[l] || i >= leaf.pending.size() || i >= cap[l]) {
				continue;
			}
			any = true;
			SubmitRep(l, leaf.pending[i]);
		}
		if (!any) {
			break;
		}
	}
	for (idx_t l = 0; l < n; l++) {
		if (!ready[l]) {
			continue;
		}
		auto &pending = leaves[l].pending;
		if (cap[l] < pending.size()) {
			pending.erase(pending.begin(), pending.begin() + NumericCast<int64_t>(cap[l])); // the rest waits
		} else {
			pending.clear();
		}
	}
}

void AILeafRegionState::ReapLanded() {
	if (!dispatcher) {
		return;
	}
	vector<AIAsyncDispatcher::Landed> got;
	dispatcher->Reap(got);
	if (got.empty()) {
		return;
	}
	// Record every landed verdict first, then re-decide the rows behind them: a row whose other leaf also
	// landed in this batch resolves without being queued on it.
	vector<uint32_t> waiters;
	for (auto &g : got) {
		const idx_t l = g.key >> 32;
		const auto rep_id = static_cast<uint32_t>(g.key & 0xFFFFFFFFULL);
		// A NULL value is a call that got no answer: the rep is decided but invalid, exactly as the inline
		// wave path records it, so the row's tree evaluates with an unknown there.
		const bool valid = !g.value.IsNull();
		ApplyVerdict(l, rep_id, valid && BooleanValue::Get(g.value), valid);
		if (limit >= 0) {
			RecordAnswerTime(g.seconds); // as its worker measured it (LateBefore)
		}
		auto &rep = leaves[l].reps[rep_id];
		if (LimitByRow() && LimitTrace()) {
			fprintf(stderr, "[limit] %.3fs answer leaf %llu for row %u%s: %s\n", TraceSeconds(), (unsigned long long)l,
			        rep.waiters.empty() ? 0 : rep.waiters[0], rep.waiters.size() > 1 ? " and others" : "",
			        !valid ? "none" : (BooleanValue::Get(g.value) ? "true" : "false"));
		}
		waiters.insert(waiters.end(), rep.waiters.begin(), rep.waiters.end());
		rep.waiters.clear();
		rep.waiters.shrink_to_fit();
	}
	RefreshStalePredictions(waiters.data(), waiters.size());
	for (idx_t i = 0; i < waiters.size(); i++) {
		DecideRow(waiters[i]);
		// A verdict on a shared rep re-decides every row behind it (above a join: hundreds of thousands).
		// Start the next leaf's calls while the rest are still being re-decided.
		if ((i & 4095) == 4095) {
			DispatchPending();
		}
	}
}

void AILeafRegionState::WaitAndReap() {
	t_wait += dispatcher->WaitAny();
	waits++;
	ReapLanded();
}

void AILeafRegionState::RunInlineWave(idx_t l) {
	auto &leaf = leaves[l];
	AILeafWave wave;
	wave.leaf = l;
	const idx_t take = MinValue<idx_t>(leaf.pending.size(), wave_cap);
	for (idx_t i = 0; i < take; i++) {
		const uint32_t rep_id = leaf.pending[i];
		if (leaf.reps[rep_id].has_hint_row) {
			leaf.reps[rep_id].reuse_hint = ReuseHintFor(leaf.reps[rep_id].hint_row, l);
		}
		leaf.reps[rep_id].state = 2;
		leaf.reps[rep_id].p_asked = leaf.reps[rep_id].p; // as SubmitRep
		wave.reps.push_back(rep_id);
		wave.texts.prompt.push_back(leaf.texts.prompt[rep_id]);
		wave.texts.pred_text.push_back(leaf.texts.pred_text[rep_id]);
		wave.texts.input_text.push_back(leaf.texts.input_text[rep_id]);
		wave.texts.cost.push_back(leaf.texts.cost[rep_id]);
		wave.texts.valid.push_back(leaf.texts.valid[rep_id]);
		wave.texts.reuse_hint.push_back(leaf.reps[rep_id].reuse_hint);
		wave.texts.lead_span.push_back(leaf.texts.lead_span[rep_id]);
		wave.texts.head = leaf.texts.head;
	}
	leaf.pending.erase(leaf.pending.begin(), leaf.pending.begin() + NumericCast<int64_t>(take));
	if (dispatched == 0) {
		t_first_call = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
		rows_at_first_call = row_result.size();
	}
	dispatched += take;
	AILeafEvaluate(context, call, l, wave.texts, query_text, wave.out_result, wave.out_valid);
	vector<uint32_t> waiters;
	for (idx_t i = 0; i < wave.reps.size(); i++) {
		ApplyVerdict(l, wave.reps[i], wave.out_result[i] != 0, wave.out_valid[i] != 0);
		auto &rep = leaf.reps[wave.reps[i]];
		waiters.insert(waiters.end(), rep.waiters.begin(), rep.waiters.end());
		rep.waiters.clear();
		rep.waiters.shrink_to_fit();
	}
	RefreshStalePredictions(waiters.data(), waiters.size());
	for (const auto row : waiters) {
		DecideRow(row);
	}
}

bool AILeafRegionState::Pump(idx_t limit_floor) {
	if (limit < 0) {
		ReapLanded();
		DispatchPending();
		return false;
	}
	if (LimitByRow()) {
		return PumpLimit(false);
	}
	// Under a LIMIT the floor's job is to stop early: evaluate inline and re-check after every wave.
	for (;;) {
		idx_t ready = n;
		for (idx_t l = 0; l < n; l++) {
			if (!leaves[l].pending.empty() && leaves[l].pending.size() >= limit_floor) {
				ready = l;
				break;
			}
		}
		if (ready == n) {
			return false;
		}
		RunInlineWave(ready);
		if (LimitMet()) {
			return true;
		}
	}
}

bool AILeafRegionState::PumpLimit(bool final) {
	const idx_t cap =
	    MaxValue<idx_t>(AIConfig::Get().leaf_lookahead, 1) * MaxValue<idx_t>(AIConfig::Get().max_concurrency, 1);
	for (;;) {
		ReapLanded();
		if (LimitMet()) {
			return true;
		}
		DispatchBounded(cap);
		if (LimitMet()) {
			return true;
		}
		const idx_t out = dispatcher ? dispatcher->Outstanding() : 0;
		idx_t waiting = 0; // calls known and not yet asked (DispatchBounded leaves the lists exact)
		for (idx_t l = 0; l < n; l++) {
			waiting += leaves[l].pending.size();
		}
		if (out == 0) {
			return false; // nothing in flight and nothing that may go: more input, or every row is decided
		}
		if (!final && !need_gated && waiting < cap) {
			return false; // less than a pool's worth of calls is ready behind the ones in flight: take more input
		}
		if (need_gated && late_until >= 0.0) {
			// The rows that wait are held back by a slow call counted as a passer: it counts for a bounded
			// time, so they are looked at again then, whether or not an answer has landed (without this a
			// drained pool would wait for the slow call itself, however long it takes).
			const double left = late_until - TraceSeconds();
			if (left > 0.0) {
				t_wait += dispatcher->WaitAny(left + 0.001);
				waits++;
			}
			continue;
		}
		WaitAndReap(); // the pool is full, or the rows that wait are held back: the next answer decides
	}
}

void AILeafRegionState::Drain() {
	while (dispatcher && dispatcher->Outstanding() > 0) {
		WaitAndReap();
	}
}

void AILeafRegionState::Finish() {
	if (LimitMet()) {
		return;
	}
	if (limit >= 0) {
		if (LimitByRow()) {
			PumpLimit(true);
		} else {
			Pump(1);
		}
		return;
	}
	// Invariant: every undecided row waits on a rep that is pending or outstanding, so when both are empty
	// every row is decided.
	for (;;) {
		ReapLanded();
		DispatchPending(/*flush=*/true);
		if (!dispatcher || dispatcher->Outstanding() == 0) {
			return;
		}
		WaitAndReap();
	}
}

void AILeafRegionState::FlushDispatch() {
	ReapLanded();
	DispatchPending(/*flush=*/true);
}

void AILeafRegionState::DecideThrough(idx_t row) {
	for (;;) {
		FlushDispatch();
		if (row_result[row] != -2) {
			return;
		}
		// Invariant: an undecided row waits on a rep that is pending or in flight, and FlushDispatch just
		// dispatched every pending rep, so something is outstanding; wait for a verdict and re-decide.
		if (!dispatcher || dispatcher->Outstanding() == 0) {
			throw InternalException("AI region: row %llu undecided with nothing in flight", row);
		}
		WaitAndReap();
	}
}

idx_t AILeafRegionState::DecidedPrefix(idx_t from, idx_t to) const {
	idx_t n_ready = 0;
	for (idx_t r = from; r < to && row_result[r] != -2; r++) {
		n_ready++;
	}
	return n_ready;
}

Value AILeafRegionState::RowValue(idx_t row) const {
	if (row >= limit_cut) {
		return Value::BOOLEAN(false); // beyond the row that completed the LIMIT: no part of the answer
	}
	const int8_t r = row_result[row];
	if (r == 1) {
		return Value::BOOLEAN(true);
	}
	if (r == -1) {
		return Value(LogicalType::BOOLEAN);
	}
	return Value::BOOLEAN(false);
}

string AILeafRegionState::TimingSummary() const {
	return StringUtil::Format("embed=%.1fs refresh=%.1fs(%llu) decide=%.1fs warm_gate=%.1fs wait=%.1fs(%llu) "
	                          "calls=%llu first_call=%.1fs@%llu rows",
	                          t_embed, t_refresh, refreshes, t_decide, t_warm_gate, t_wait, waits, dispatched,
	                          t_first_call, rows_at_first_call);
}

void AILeafRegionState::Results(vector<Value> &out) const {
	for (idx_t row = 0; row < row_result.size(); row++) {
		out.push_back(RowValue(row)); // FALSE as well for rows an early stop left undecided or cut off
	}
}

} // namespace duckdb
