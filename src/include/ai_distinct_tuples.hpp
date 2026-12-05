//===----------------------------------------------------------------------===//
// ai_distinct_tuples.hpp
//
// The rows a DISTINCT above an AI operator will output, numbered as DuckDB groups them.
//===----------------------------------------------------------------------===//
#pragma once

#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/types/hash.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"

namespace duckdb {

//! Tuples numbered by SQL equality: two tuples get one id exactly when every column IS NOT DISTINCT FROM the
//! other tuple's -- NULL with NULL, -0.0 with 0.0, NaN with NaN, '30 days' with '1 month' -- which is how the
//! DISTINCT (or the GROUP BY without aggregates) above will group them. A LIMIT pushed through that DISTINCT
//! counts these ids. DuckDB's hash only finds the candidates (equal values hash equal); the values decide, so
//! two different values that share a hash (1 and 2^64 as HUGEINT) stay two tuples. A count by the values' text
//! or bits told equal values apart and stopped short of k rows; a count by their hash alone merged different
//! ones, and a row taken for one already in the answer was left out of it.
class AIDistinctTuples {
public:
	//! The tuple's id: that of an equal tuple seen before, or the next free one.
	uint32_t IdOf(vector<Value> tuple) {
		hash_t hash = 0;
		for (auto &value : tuple) {
			hash = CombineHash(hash, value.Hash());
		}
		auto &candidates = by_hash[hash];
		for (const uint32_t id : candidates) {
			auto &seen = tuples[id];
			bool equal = true;
			for (idx_t c = 0; c < tuple.size() && equal; c++) {
				equal = Value::NotDistinctFrom(tuple[c], seen[c]);
			}
			if (equal) {
				return id;
			}
		}
		const auto id = NumericCast<uint32_t>(tuples.size());
		candidates.push_back(id);
		tuples.push_back(std::move(tuple));
		return id;
	}
	const vector<Value> &Tuple(uint32_t id) const {
		return tuples[id];
	}
	idx_t Size() const {
		return tuples.size();
	}

private:
	unordered_map<hash_t, vector<uint32_t>> by_hash;
	vector<vector<Value>> tuples;
};

} // namespace duckdb
