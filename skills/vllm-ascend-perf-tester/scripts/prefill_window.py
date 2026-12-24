"""Recompute a fixed-length pure-prefill run from a client CSV, excluding warmup.

One row per request: id, success (true/false or 1/0), retries, input_tokens,
output_tokens, start_time, first_token_time, end_time. All times are seconds
on one monotonic clock. Use actual send and first generated token arrival.
This checks the full run only. Verify cache eligibility and SSE parsing separately.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summarize(rows, expected, input_len, concurrency):
    if min(expected, input_len, concurrency) < 1:
        raise ValueError("Expected positive request count, input length and concurrency")
    seen, requests = set(), []
    for line, row in enumerate(rows, 2):
        request_id = (row["id"] or "").strip()
        if not request_id or request_id in seen:
            raise ValueError(f"Missing or duplicate ID on line {line}")
        seen.add(request_id)
        if (row["success"] or "").strip().lower() not in {"true", "1"} or int(row["retries"]) != 0:
            raise ValueError(f"Failed or retried request on line {line}")
        if int(row["input_tokens"]) != input_len or int(row["output_tokens"]) != 1:
            raise ValueError(f"Token count mismatch on line {line}")
        times = tuple(float(row[k]) for k in ("start_time", "first_token_time", "end_time"))
        if not all(map(math.isfinite, times)) or not times[0] < times[1] <= times[2]:
            raise ValueError(f"Invalid timing on line {line}")
        requests.append(times)

    if len(requests) != expected:
        raise ValueError(f"Expected {expected} requests, got {len(requests)}")
    requests.sort(key=lambda r: r[0])
    starts, firsts, ends = zip(*requests)
    events = [(s, 1) for s in starts] + [(e, -1) for e in ends]
    active = peak = 0
    for _, change in sorted(events):  # Release completed slots before simultaneous sends.
        active += change
        peak = max(peak, active)
    if peak > concurrency:
        raise ValueError(f"Peak in-flight count {peak} exceeds cap {concurrency}")

    window = max(ends) - starts[0]
    span = starts[-1] - starts[0]
    ttft = [first - start for first, start in zip(firsts, starts)]
    ordered = sorted(ttft)

    def percentile(p):
        pos = (expected - 1) * p
        lo = int(pos)
        return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)

    # Contiguous groups by actual send order, including every request once.
    groups = min(4, expected)
    cuts = [i * expected // groups for i in range(groups + 1)]
    return {
        "requests": expected, "peak_in_flight": peak, "window_s": window,
        "send_qps": (expected - 1) / span if span else None,
        "completed_qps": expected / window, "input_tps": expected * input_len / window,
        "mean_ttft_s": statistics.mean(ttft),
        "p90_ttft_s": percentile(0.9), "p99_ttft_s": percentile(0.99),
        "segment_mean_ttft_s": [statistics.mean(ttft[a:b]) for a, b in zip(cuts, cuts[1:])],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            result = summarize(csv.DictReader(stream), args.requests, args.input_len, args.concurrency)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
