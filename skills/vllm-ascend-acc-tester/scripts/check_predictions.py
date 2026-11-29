"""Check coverage of an AISBench single-sample API prediction JSONL with IDs 0..N-1."""

import argparse
from collections import Counter
import json
from pathlib import Path


def check_coverage(path, expected):
    counts = Counter()
    failed = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict) or type(row.get("id")) is not int or type(row.get("success")) is not bool:
                raise ValueError(f"Line {line_number}: expected integer id and boolean success")
            sample_id = row["id"]
            counts[sample_id] += 1
            if not row["success"]:
                failed.append(sample_id)

    target = set(range(expected))
    return {
        "expected": expected,
        "records": counts.total(),
        "missing_ids": sorted(target - counts.keys()),
        "unexpected_ids": sorted(counts.keys() - target),
        "duplicate_ids": sorted(i for i, count in counts.items() if count > 1),
        "failed_ids": sorted(set(failed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    if args.expected < 1:
        parser.error("--expected must be positive")
    try:
        report = check_coverage(args.predictions, args.expected)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report))
    return int(any(report[key] for key in ("missing_ids", "unexpected_ids", "duplicate_ids", "failed_ids")))


if __name__ == "__main__":
    raise SystemExit(main())
