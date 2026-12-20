//===----------------------------------------------------------------------===//
// exec/ai_leaf_region.hpp -- the leaf-factorized state of an AI region over a folded node
//
// Representation: one dictionary PER LEAF on that leaf's own columns, so the region holds |A| + |B| reps
// where the tuple dictionary would hold |A| x |B| (agent_bench Q19: 9,537 vs 1.68M). A row is a vector of
// rep ids, one per leaf; a rep carries its texts, the model's P(true) and, once asked, its verdict.
// Evaluation: per ROW, the next leaf to ask is chosen by the same DP the per-row batch uses, over the
// row's rep-level predictions and costs; the row then waits on that leaf's rep. A rep that some undecided
// row waits on becomes `pending`. Without a LIMIT, pending reps are dispatched one at a time to an
// asynchronous pool (exec/ai_async_dispatcher.hpp) as soon as they are known, and each verdict re-decides
// the rows waiting on it the moment it lands -- no batch to fill, no batch to finish. A LIMIT pushed into
// the region makes it count the passing rows and stop at k: it serves its calls by row from the same pool
// (LimitByRow: the earliest waiting row first, so a row that passed one leaf asks its next before a new row
// asks its first) and stops when the decided prefix of its input holds k passers, which are then the first
// k in input order. So a
// leaf is asked exactly for the reps some row still needed: Q17's customers all fail and its order leaf
// is never asked. Single-owner: every method runs on the thread feeding the region; dispatched units
// touch only their own copies.
//===----------------------------------------------------------------------===//
#pragma once

#include "ai_dedup.hpp"
#include "ai_distinct_tuples.hpp"
#include "exec/ai_async_dispatcher.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <chrono>
#include <functional>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {

class ClientContext;

//! One inline leaf batch (LIMIT path only).
struct AILeafWave {
	idx_t leaf = 0;
	vector<uint32_t> reps;
	AILeafTexts texts;
	vector<char> out_result, out_valid;
};

class AILeafRegionState {
public:
	//! `limit_distinct_cols`: with a LIMIT that reached the region through a plain DISTINCT, the child columns
	//! the DISTINCT keys on -- the early stop then counts distinct passing tuples over them, not passing rows.
	AILeafRegionState(ClientContext &context, const BoundFunctionExpression &eval_call,
	                  const vector<LogicalType> &child_types, int64_t limit, vector<idx_t> limit_distinct_cols = {});
	~AILeafRegionState();
	//! An un-pushed LIMIT above: the consumer may stop early, so pending calls are served in ROW order, cold or
	//! warm (the earliest waiting row first, see RowOrder). A slot that frees while an earlier row's answer is out
	//! still goes to a later row, so an early stop can waste answered calls as well as those in flight.
	bool under_limit = false;
	//! The rows are a join's rows (LogicalAIRegion::above_join), see LimitByRow.
	bool above_join = false;
	//! The LIMIT is an ORDER BY ... LIMIT's and the input arrives sorted by its keys: only the first k passers in
	//! input order answer it, so the LIMIT is served by row in every shape (LimitByRow), never in waves, which
	//! stop at whichever k passers they find first.
	bool limit_in_order = false;

	//! Fold a child chunk in slices of ai_leaf_slice_rows rows (default 20): each slice is deduped, its new
	//! reps get texts + predictions (one batched embed per leaf), and each new row picks its first leaf.
	//! Between slices, landed verdicts
	//! are applied and pending reps dispatched (or, under a LIMIT, floor-sized waves are evaluated inline), so
	//! the first calls start after the first slice's features and later slices are decided by a model already
	//! trained on earlier verdicts. Returns the number of the chunk's rows ingested (whole slices); fewer than
	//! the chunk holds only when the LIMIT was met part-way (`limit_met`), after which the caller stops
	//! feeding and must buffer only the ingested prefix, so the buffered rows and the results stay aligned.
	idx_t Append(DataChunk &chunk, idx_t limit_floor, bool &limit_met);
	//! Apply every landed verdict and dispatch every pending rep, without blocking; under a LIMIT, serve the
	//! calls by row (PumpLimit) or, where the waves stay (LimitByRow), evaluate inline waves of at least
	//! `limit_floor` reps. Returns true once the LIMIT is met.
	bool Pump(idx_t limit_floor);
	//! Settle every dispatched unit (before the state changes owner). Pending reps stay pending.
	void Drain();
	//! Finish: evaluate whatever is still needed until every row is decided (or the LIMIT is met).
	void Finish();
	//! Streaming output (no LIMIT): apply landed verdicts and dispatch every pending rep, without waiting.
	void FlushDispatch();
	//! Streaming output: wait until `row` is decided (verdicts keep landing from the pool meanwhile).
	void DecideThrough(idx_t row);
	//! Streaming output: how many rows from `from` (exclusive end `to`) are decided, without waiting.
	idx_t DecidedPrefix(idx_t from, idx_t to) const;
	//! The result of one decided row (see Results).
	Value RowValue(idx_t row) const;
	//! One result per appended row, in append order: BOOLEAN, NULL (a needed leaf had no verdict), or
	//! FALSE for rows a LIMIT early-stop left undecided or that lie beyond the row that completed it.
	void Results(vector<Value> &out) const;

	//! Whether a region over `eval_call` serves a LIMIT pushed into it by row (see LimitByRow), for EXPLAIN.
	static bool ServesLimitByRow(const BoundFunctionExpression &eval_call, bool above_join);

	idx_t RowCount() const {
		return row_result.size();
	}
	//! The rows this segment hands on as passing (see Results).
	int64_t Passed() const {
		return limit_cut != DConstants::INVALID_INDEX ? limit_counted : passed;
	}
	//! The LIMIT is met: k passing rows, or k distinct passing tuples in distinct mode. Served by row, the k
	//! must lie in the DECIDED PREFIX of the input (AdvanceLimitFrontier): the answer is then the first k
	//! passers in input order, whichever calls happened to land first.
	bool LimitMet() const {
		if (limit < 0) {
			return false;
		}
		if (LimitByRow()) {
			return limit_counted >= limit;
		}
		return distinct_cols.empty() ? passed >= limit : passed_keys.size() >= NumericCast<idx_t>(limit);
	}
	//! Distinct mode: add this segment's passing tuples to `out` (numbered there by the same equality).
	void MergePassedKeys(AIDistinctTuples &out) const;
	//! Calls dispatched (or, under a LIMIT, reps evaluated in inline waves).
	idx_t Dispatched() const {
		return dispatched;
	}
	vector<idx_t> DistinctPerLeaf() const;
	//! Where the owning thread's time went (seconds): batched embeds in FlushStage, JIT re-predictions,
	//! row decisions, the warm gate, and waiting for verdicts. Diagnostic for the [leaf-region] log line.
	string TimingSummary() const;

private:
	struct Rep {
		double p = 0.5;
		double p_asked = 0.5; //! p at submission: verdicts are compared with the estimate they were asked at
		uint64_t p_step = 0;  //! model training step the prediction was made at (stale once it advances)
		vector<float> feat;   //! selectivity feature, embedded once at staging; a refresh is a forward pass
		double cost = 1.0;
		bool valid = true;
		int8_t verdict = -1;      //! -1 unknown, 0 false, 1 true (meaningful once state == DONE)
		uint8_t state = 0;        //! 0 idle, 1 pending, 2 in flight, 3 done
		vector<uint32_t> waiters; //! rows waiting on this rep's verdict
		//! Expected later reads of the prompt's leading span (the prefix-cache write hint): the largest over
		//! the rows that scheduled this rep, each from its own order and predictions. -1 = unknown: no other
		//! leaf of this node shares the span, so any reuse is in another operator the node cannot see (the
		//! client's adaptive rule then decides).
		double reuse_hint = -1.0;
		//! The row that scheduled this rep (its order and predictions produce the hint). The hint is
		//! recomputed at DISPATCH time from the verdicts observed by then: a whole chunk of rows is decided
		//! before any answer lands, so a scheduling-time hint would write every row on the cold prediction.
		uint32_t hint_row = 0;
		bool has_hint_row = false;
		bool async_inflight = false; //! submitted to the async dispatcher and not yet landed
		double expect = 0.0;     //! LIMIT by row: the passers expected of the rows that waited when it was submitted
		uint32_t first_row = 0;  //! LIMIT by row: the earliest of those rows
		uint32_t queue_row = 0;  //! row order: the row its latest row_queue entry names (the earliest, by row)
		bool late_spent = false; //! LIMIT by row: it has counted as a passer for as long as a slow call may
		uint32_t redecided = 0;  //! the DispatchBounded call that last re-decided its waiters
		uint32_t kept = 0;       //! row order: the DispatchBounded call that last kept it in its pending list
	};
	struct Leaf {
		vector<idx_t> key_cols;
		std::unordered_map<string, uint32_t> dict;
		vector<Rep> reps;
		AILeafTexts texts;        //! per rep (index-aligned with `reps`)
		vector<uint32_t> pending; //! reps some undecided row waits on, not yet dispatched
		DataChunk stage;          //! rows of reps whose texts are not built yet
		vector<uint32_t> stage_reps;
	};

	//! Per leaf: the row-varying operand its prompt LEADS with (its expression text), empty for a constant-first
	//! prompt. Leaves leading with the same operand share a provider-cached span; the write hint counts the row's
	//! later such leaves.
	vector<string> lead_key;
	//! Per leaf: another leaf of the node carries the same sharing tag, so this leaf's span is read by it. Only
	//! then do the observed pass rates feed a write decision, and only then is dispatch held to the window.
	vector<char> has_partner;
	bool AppendSlice(DataChunk &chunk, idx_t begin, idx_t end);
	void FlushStage(idx_t leaf);
	//! Re-predict a rep's P(true) if the model has trained since it was predicted: a forward pass over the
	//! rep's stored feature, never a request; bounded by reps x training steps, never rows. The fallback
	//! behind RefreshStalePredictions for a rep that one missed (a step landing between the two).
	void RefreshPrediction(Leaf &leaf, uint32_t rep_id);
	//! Before deciding `rows`, re-predict their open reps whose prediction predates the model's latest
	//! training step, all in ONE blocked forward pass (the same values as one pass per rep). Exactly the reps
	//! the lazy per-rep refresh would have touched, without a lock, allocation and weight-matrix walk each.
	void RefreshStalePredictions(const uint32_t *rows, idx_t count);
	void DecideRow(uint32_t row);
	//! The prefix-cache write hint of leaf `l` for `row`: the expected later reads of the row's other leaves on
	//! the same leading span, on the pass rates observed so far (shrunk toward the predictions). -1 = unknown.
	double ReuseHintFor(uint32_t row, idx_t l);
	//! A verdict landed on (leaf, rep): record it, then re-decide every row waiting on it.
	void ApplyVerdict(idx_t leaf, uint32_t rep_id, bool value, bool valid);
	//! Hand pending reps to the dispatcher (round-robin over the leaves): all of them once the model is warm
	//! (or on `flush`), else only leaves with a concurrency-wide batch pending.
	void DispatchPending(bool flush = false);
	//! DispatchPending under SET ai_leaf_lookahead: at most `cap` outstanding, rows re-decided at submission.
	void DispatchBounded(idx_t cap);
	void SubmitRep(idx_t l, uint32_t rep_id);
	uint32_t dispatch_gen = 0;
	//! Under an un-pushed LIMIT (two or more leaves, ai_leaf_lookahead on) a free slot goes to the pending rep
	//! whose row is the EARLIEST, whatever its leaf: a row that passed its first leaf asks its next one before
	//! any later row asks its first. The source hands rows out in input order, so this is the order in which
	//! the consumer can use the answers, and the calls in flight when it stops are the only ones wasted. The
	//! leaf-by-leaf order of DispatchBounded serves leaf 0's queue first; there the rows already half decided
	//! wait while the region asks the first question of the whole input.
	bool RowOrder() const;
	//! A LIMIT pushed into the region (ai_leaf_lookahead on; see ServesLimitByRow for the one shape left out):
	//! the region knows k, so it serves its calls by row from the asynchronous pool, as under an un-pushed
	//! LIMIT, and counts the passers itself (PumpLimit). The inline waves it replaces asked one leaf at a time:
	//! a row that had passed its first leaf waited until max(k, ai_concurrency) such rows had piled up, while
	//! the first leaf went on with new rows (10% AND 80%, LIMIT 50: 1,200 calls where a row-by-row evaluation
	//! makes 663, on one slot as on twenty). A region of one leaf has no second question to put first; by row
	//! it asks exactly the rows up to the k-th passer on one slot, and with more slots than the LIMIT needs it
	//! opens the rows it is expected to need and not the whole pool (see LimitNeedMargin).
	bool LimitByRow() const;
	//! Pending calls are served by row: RowOrder() or LimitByRow().
	bool ServeByRow() const {
		return RowOrder() || LimitByRow();
	}
	//! LimitByRow: apply what landed, hand free slots to the earliest waiting rows, and wait while the pool is
	//! full or the rows that wait are held back (not needed, or not yet: DispatchBounded). Returns true once
	//! the LIMIT is met; false when more input is wanted (with `final`: when nothing is left to ask).
	bool PumpLimit(bool final);
	//! LimitByRow: P(the row's tree comes out true) from its verdicts so far and the leaves' estimates.
	double RowPassEstimate(uint32_t row) const;
	//! LimitByRow: rows [0, limit_frontier) are decided, and limit_counted of them pass (distinct tuples under a
	//! DISTINCT: prefix_keys). The LIMIT is met when that count reaches k, and limit_cut is then the row after
	//! the k-th: the rows from there on are no part of the answer, even those a call has answered TRUE. So the
	//! answer is the first k passers in input order -- what one request at a time returns, and what the plain
	//! filter returns -- and does not depend on which answers landed first (stopping at the k-th answer to land
	//! returned another k rows from run to run: a CTE read twice gave two samples).
	idx_t limit_frontier = 0;
	int64_t limit_counted = 0;
	std::unordered_set<uint32_t> prefix_keys;
	idx_t limit_cut = DConstants::INVALID_INDEX;
	void AdvanceLimitFrontier();
	idx_t row_decisions = 0; //! rows DecideRow has settled so far (DispatchBounded recounts when it moves)
	//! LimitByRow: the passers expected of the calls in flight whose rows start before `row` (see Rep::expect).
	double ExpectBefore(uint32_t row) const;
	//! LimitByRow: the calls in flight, as (leaf, rep).
	vector<std::pair<idx_t, uint32_t>> inflight_reps;
	//! LimitByRow, a region of one plain ai_filter (SlowRule): the calls in flight for rows before `row` that
	//! have been running for more than 1.5 and at most 2.5 times the median response time of the latest
	//! answers. The rows such a call would bring if it answers true count as passers (`late`; distinct tuples
	//! not yet in the answer under a DISTINCT), and what it was expected to bring leaves the sum
	//! (`late_expect`): a slow answer is the model reasoning longer, which it does before it affirms. `ages`
	//! is the dispatcher's list of running calls; `until` is when the first of them stops counting
	//! (TraceSeconds; negative if none). See LimitSlowFactor.
	void LateBefore(uint32_t row, const std::unordered_map<idx_t, double> &ages, double &late, double &late_expect,
	                double &until);
	//! The slow-call rule applies: one leaf, a plain ai_filter, not negated. A negated or wrapped call, a
	//! comparison of a classification or a score passes on another answer than "true", and a slow answer says
	//! nothing about it (-1 = not worked out yet).
	bool SlowRule() const;
	mutable int8_t slow_rule = -1;
	//! The response times of the latest answers (a ring), as the workers measured them, and their median.
	vector<double> answer_times;
	idx_t answer_count = 0;
	double answer_median = 0.0;
	idx_t answer_median_of = 0;
	void RecordAnswerTime(double seconds);
	//! The last DispatchBounded held a call back with slow calls counted as passers: the moment (TraceSeconds)
	//! the first of them stops counting, when the held rows are looked at again even if no answer has landed.
	//! Negative: no such moment.
	double late_until = -1.0;
	//! Since when (TraceSeconds) calls have been held back on slow calls without one being sent; negative:
	//! not held. Such a hold lasts one median response time at most, after which the slow calls that caused it
	//! no longer count (Rep::late_spent).
	double late_hold_since = -1.0;
	//! LimitByRow: the last DispatchBounded held a call back: the calls in flight for the rows before it are
	//! expected to bring the passers still missing (the gate), or k passers are already known before it.
	bool need_gated = false;
	//! LimitByRow's answer, worked out once (the region is told `above_join` after it is built): -1 = not yet.
	mutable int8_t limit_by_row = -1;
	//! SET ai_debug_log = 'limit': one stderr line per call sent or held back, per answer, per passing row.
	bool LimitTrace() const;
	double TraceSeconds() const {
		return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
	}
	//! Row order: every rep that turned pending, as (the row it turned pending for, leaf, rep), smallest row on
	//! top. Entries are not removed when their rep is submitted or re-decided away; a popped entry whose rep is
	//! no longer pending is dropped.
	typedef std::tuple<uint32_t, uint32_t, uint32_t> RowPending;
	std::priority_queue<RowPending, vector<RowPending>, std::greater<RowPending>> row_queue;
	//! Every leaf has a batch of verdicts and the model has trained on them (always true for one leaf), or
	//! ai_leaf_cold_slices slices are in.
	bool Warm() const;
	//! Verdicts per leaf before the model counts as warm (20; AI_LEAF_GATE_LABELS overrides for experiments).
	static idx_t GateLabels();
	//! Apply every verdict that has landed, without blocking.
	void ReapLanded();
	//! The P(true) DecideRow orders leaf `l` by for a rep the model predicted `p_mlp` for (ai_leaf_prior).
	double OrderingP(idx_t l, double p_mlp) const;
	vector<double> sum_logit_pask; //! per leaf: sum over observed verdicts of logit(model P when asked)
	//! Wait for at least one verdict, then apply what landed.
	void WaitAndReap();
	//! LIMIT path: evaluate one inline wave of up to `wave_cap` of leaf `l`'s pending reps.
	void RunInlineWave(idx_t l);
	//! Distinct mode: the row's tuple over `distinct_cols`, interned to an id (one string per distinct tuple).
	uint32_t DistinctKeyOf(DataChunk &chunk, idx_t row);

	ClientContext &context;
	const BoundFunctionExpression &call;
	shared_ptr<AIFilterTreeNode> tree;
	const idx_t n;
	const int64_t limit;
	//! LIMIT in waves (ai_leaf_lookahead = 0, or the join shape ServesLimitByRow leaves out): reps per inline
	//! wave, max(k, ai_concurrency) (see AIRegionWaveSize): a wave fills the pool once, and the next wave is
	//! asked only if the passers so far are fewer than k.
	const idx_t wave_cap;
	const vector<idx_t> distinct_cols;
	AIDistinctTuples dtuples;                 //! the distinct tuples, numbered as the DISTINCT above groups them
	vector<uint32_t> row_dkey;                //! per row, its distinct tuple id (distinct mode only)
	std::unordered_set<uint32_t> passed_keys; //! distinct tuples of the rows decided TRUE
	//! Distinct mode: per tuple, the earliest row decided TRUE. A later row of the tuple adds nothing and is
	//! not asked; an EARLIER one still is, since it moves the tuple forward in the input order.
	std::unordered_map<uint32_t, uint32_t> key_first_pass;
	const string query_text;
	vector<LogicalType> child_types;
	vector<Leaf> leaves;
	vector<uint32_t> row_reps; //! n per row
	vector<int8_t> row_result; //! -2 undecided, -1 NULL, 0 false, 1 true
	int64_t passed = 0;
	idx_t dispatched = 0;
	vector<idx_t> landed; //! verdicts landed per leaf (the warm gate waits for a batch on every leaf)
	//! Per leaf: valid verdicts seen and how many were true -- this query's own pass rate, which the prefix-
	//! cache write decision trusts over the cold model's prediction once a few answers are in (shrunk toward
	//! the prediction with a prior of PASS_RATE_PRIOR answers). The leaf order uses them under
	//! SET ai_leaf_prior = calibrated, to set the model's level for the leaf (OrderingP).
	vector<idx_t> observed_n, observed_true;
	//! Per leaf: reps in flight on the async dispatcher. A leaf whose reps carry a write hint is held to one
	//! concurrency-wide window in flight until it has that many verdicts, so every later submission's hint
	//! sees real pass rates (a backlog submitted cold writes every row on the model's neutral guess).
	vector<idx_t> async_inflight;
	idx_t slices_ingested = 0; //! slices appended without a LIMIT (SET ai_leaf_cold_slices bounds the cold phase)
	//! Owning-thread time accounting (seconds), see TimingSummary.
	double t_embed = 0, t_refresh = 0, t_decide = 0, t_wait = 0, t_warm_gate = 0;
	idx_t refreshes = 0, waits = 0;
	std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
	double t_first_call = -1; //! seconds from construction to the first dispatch
	idx_t rows_at_first_call = 0;
	unique_ptr<AILeafUnitEvaluator> evaluator;
	//! MUST STAY LAST: destroyed first, so its workers are joined before anything they read is freed.
	unique_ptr<AIAsyncDispatcher> dispatcher;
};

} // namespace duckdb
