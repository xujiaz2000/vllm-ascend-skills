"""Check one single-turn AISBench steady-state run against its request details."""

import argparse
import csv
import json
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


def print_decode_metrics(report_path, report, output_tokens):
    throughput = report["Output Token Throughput"]["stable"]
    if throughput is None or throughput == "":
        raise ValueError("Missing stable system output throughput")
    if output_tokens == 1:
        print("Stable TPOT: no decode interval for a single output token")
    else:
        csv_path = report_path.with_suffix(".csv")
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [
                row
                for row in csv.DictReader(stream)
                if row["Stage"] == "stable" and row["Performance Parameters"] == "TPOT"
            ]
        if len(rows) != 1:
            raise ValueError(f"Expected one stable TPOT row in {csv_path}")
        row = rows[0]
        if not row.get("Average") or not row.get("P90"):
            raise ValueError(f"Missing stable TPOT statistics in {csv_path}")
        if row.get("N") and int(row["N"]) != report["Total Requests"]["stable"]:
            raise ValueError("Stable TPOT sample count differs between the CSV and JSON reports")
        print(f"Stable TPOT per output token: mean {row['Average']}, P90 {row['P90']}")
    print(f"Stable system output throughput: {throughput}")


def check_run(report_path, expected, decode_lengths=None):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    details = report_path.with_name(f"{report_path.stem}_details.jsonl")
    total, failed, inputs, outputs = read_counts(details)
    print(f"Full run: {total} requests, {total - failed} succeeded, {failed} failed")
    for label, lengths in (("Input", inputs), ("Output", outputs)):
        if lengths:
            print(f"{label} tokens per successful request: {min(lengths)}..{max(lengths)}")

    stable = report["Total Requests"]["stable"]
    passed = report["Success Requests"]["stable"]
    errors = report["Failed Requests"]["stable"]
    peak = report["Max Concurrency"]["stable"]
    print(f"Stable stage: {stable} requests, {passed} succeeded, {errors} failed, peak concurrency {peak}")
    if total != expected or failed:
        raise ValueError(f"Expected {expected} successful requests in the full run")
    if not (0 < stable <= total and passed == stable and errors == 0 and 0 < peak <= total):
        raise ValueError("Steady-state counters are inconsistent with the full run")
    if decode_lengths is not None:
        input_tokens, output_tokens = decode_lengths
        if min(input_tokens, output_tokens) < 1:
            raise ValueError("Requested decode test lengths must be positive")
        if inputs != {input_tokens: expected} or outputs != {output_tokens: expected}:
            raise ValueError(f"Expected {input_tokens} input and {output_tokens} output tokens in every request")
        print_decode_metrics(report_path, report, output_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Native per-dataset performance JSON")
    parser.add_argument("--requests", type=int, required=True, help="Expected full-run request count")
    parser.add_argument(
        "--decode-lengths", nargs=2, type=int, metavar=("INPUT_TOKENS", "OUTPUT_TOKENS"),
        help="Check fixed token lengths and report steady-state decode metrics",
    )
    args = parser.parse_args()
    try:
        check_run(args.report, args.requests, args.decode_lengths)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Could not verify run: {exc}")
