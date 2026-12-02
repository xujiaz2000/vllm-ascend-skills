"""Check a native single-turn AISBench report against its full request details."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


def read_counts(details_path):
    ids = set()
    inputs, outputs = Counter(), Counter()
    failed = 0
    with details_path.open(encoding="utf-8") as details:
        for line_num, line in enumerate(details, 1):
            row = json.loads(line)
            request_id = row["id"]
            if request_id is None or request_id in ids:
                raise ValueError(f"Missing or duplicate request ID on line {line_num}")
            ids.add(request_id)
            success = row["success"]
            if not isinstance(success, bool):
                raise ValueError(f"Invalid success flag on line {line_num}")
            if success:
                for key, counts in (("input_tokens", inputs), ("output_tokens", outputs)):
                    n = row[key]
                    if type(n) is not int or n < 0:
                        raise ValueError(f"Invalid {key} on line {line_num}")
                    counts[n] += 1
            else:
                failed += 1
    return len(ids), failed, inputs, outputs


def latency_row(report_path, metric, stage, expected_count, require_count=False):
    csv_path = report_path.with_suffix(".csv")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["Stage"] == stage and row["Performance Parameters"] == metric
        ]
    if len(rows) != 1:
        raise ValueError(f"Expected one {stage} {metric} row in {csv_path}")
    row = rows[0]
    if not row.get("Average") or not row.get("P90"):
        raise ValueError(f"Missing {stage} {metric} statistics in {csv_path}")
    if require_count and not row.get("N"):
        raise ValueError(f"Missing {stage} {metric} sample count in {csv_path}")
    if row.get("N") and int(row["N"]) != expected_count:
        raise ValueError(f"{stage} {metric} sample count differs between the CSV and JSON reports")
    return row


def print_decode_metrics(report_path, report, output_tokens):
    throughput = report["Output Token Throughput"]["stable"]
    if throughput is None or throughput == "":
        raise ValueError("Missing stable system output throughput")
    if output_tokens == 1:
        print("Stable TPOT: no decode interval for a single output token")
    else:
        row = latency_row(report_path, "TPOT", "stable", report["Total Requests"]["stable"])
        print(f"Stable TPOT per output token: mean {row['Average']}, P90 {row['P90']}")
    print(f"Stable system output throughput: {throughput}")


def quantity(value, unit):
    fields = str(value).split()
    if len(fields) != 2 or fields[1] != unit:
        raise ValueError(f"Expected a value in {unit}, got {value!r}")
    number = float(fields[0])
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid measurement: {value!r}")
    return number


def print_prefill_metrics(report_path, report, stage):
    count = report["Total Requests"][stage]
    ttft = latency_row(report_path, "TTFT", stage, count, require_count=True)
    mean_s = quantity(ttft["Average"], "ms") / 1000
    p90_s = quantity(ttft["P90"], "ms") / 1000
    qps = quantity(report["Request Throughput"][stage], "req/s")
    print(f"{stage} TTFT: mean {mean_s:g} s, P90 {p90_s:g} s (N={count})")
    print(f"{stage} completed request throughput: {qps:g} req/s")


def check_run(report_path, expected, decode_lengths=None, prefill_input=None, stage="stable"):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    details = report_path.with_name(f"{report_path.stem}_details.jsonl")
    total, failed, inputs, outputs = read_counts(details)
    print(f"Full run: {total} requests, {total - failed} succeeded, {failed} failed")
    for label, lengths in (("Input", inputs), ("Output", outputs)):
        if lengths:
            print(f"{label} tokens per successful request: {min(lengths)}..{max(lengths)}")

    if stage not in report["Total Requests"]:
        raise ValueError(f"Native report has no {stage!r} stage")
    count = report["Total Requests"][stage]
    passed = report["Success Requests"][stage]
    errors = report["Failed Requests"][stage]
    peak = report["Max Concurrency"][stage]
    print(f"{stage.capitalize()} stage: {count} requests, {passed} succeeded, {errors} failed, peak concurrency {peak}")
    if total != expected or failed:
        raise ValueError(f"Expected {expected} successful requests in the full run")
    if not (0 < count <= total and passed == count and errors == 0 and 0 < peak <= total):
        raise ValueError(f"{stage} counters are inconsistent with the full run")
    if stage == "total" and count != total:
        raise ValueError("Native total request count differs from full request details")
    lengths = (prefill_input, 1) if prefill_input is not None else decode_lengths
    if lengths is not None:
        input_tokens, output_tokens = lengths
        if min(input_tokens, output_tokens) < 1:
            raise ValueError("Requested test lengths must be positive")
        if inputs != {input_tokens: expected} or outputs != {output_tokens: expected}:
            raise ValueError(f"Expected {input_tokens} input and {output_tokens} output tokens in every request")
        if prefill_input is not None:
            print_prefill_metrics(report_path, report, stage)
        else:
            print_decode_metrics(report_path, report, output_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Native per-dataset performance JSON")
    parser.add_argument("--requests", type=int, required=True, help="Expected full-run request count")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--decode-lengths", nargs=2, type=int, metavar=("INPUT_TOKENS", "OUTPUT_TOKENS"),
        help="Check fixed token lengths and report steady-state decode metrics",
    )
    mode.add_argument(
        "--prefill-input", type=int, metavar="INPUT_TOKENS",
        help="Check fixed input and one output token, and report TTFT and completed request throughput",
    )
    parser.add_argument(
        "--stage", choices=("stable", "total"), default="stable",
        help="Native report stage for prefill (default: stable; use total for full-run reporting)",
    )
    args = parser.parse_args()
    if args.stage == "total" and args.prefill_input is None:
        parser.error("--stage total requires --prefill-input")
    try:
        check_run(args.report, args.requests, args.decode_lengths, args.prefill_input, args.stage)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Could not verify run: {exc}")
