"""Aggregate streamed output over an independently verified decode-only window."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import mean


def token_events(stream):
    events = []
    previous_time = -1
    previous_count = 0
    for timestamp, count in stream["events"]:
        if type(timestamp) is not int or type(count) is not int:
            raise ValueError("timestamps and cumulative token counts must be integers")
        if timestamp < previous_time or count < previous_count:
            raise ValueError(f"out-of-order events for {stream['request_id']}")
        if count > previous_count:
            events.append((timestamp, count))
        previous_time, previous_count = timestamp, count
    return events


def summarize(window, streams):
    start, end = window["start_ns"], window["end_ns"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("expected 0 <= start_ns < end_ns in monotonic nanoseconds")
    ids = window["request_ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("request_ids must be a non-empty list of request ID strings")
    resident = set(ids)
    if len(ids) != len(resident):
        raise ValueError("duplicate resident request IDs")

    measured = {}
    seen = set()
    for stream in streams:
        rid = stream["request_id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"invalid or duplicate stream ID: {rid!r}")
        seen.add(rid)
        events = token_events(stream)
        times = [ts for ts, _ in events]
        left = bisect_right(times, start)
        right = bisect_right(times, end)
        if rid not in resident:
            if right > left:
                raise ValueError(f"nonresident stream {rid} emitted tokens in the window")
            continue
        if left == 0 or right - left < 2:
            raise ValueError(f"{rid} needs a positive baseline and two in-window token events")
        first_ts, first_count = events[left]
        last_ts, last_count = events[right - 1]
        if last_ts == first_ts:
            raise ValueError(f"{rid} has no measurable in-window time interval")
        measured[rid] = {
            "output_tokens": last_count - events[left - 1][1],
            "tpot_ms": (last_ts - first_ts) / (last_count - first_count) / 1e6,
        }
    if missing := resident.difference(measured):
        raise ValueError(f"missing resident streams: {sorted(missing)}")

    durations = sorted(row["tpot_ms"] for row in measured.values())
    # Linear percentile interpolation also covers a single resident stream.
    index, fraction = divmod(9 * (len(durations) - 1), 10)
    p90 = durations[index]
    if fraction:
        p90 += (durations[index + 1] - p90) * fraction / 10
    seconds = (end - start) / 1e9
    tokens = sum(row["output_tokens"] for row in measured.values())
    return {
        "resident_requests": len(measured),
        "window_seconds": seconds,
        "output_tokens": tokens,
        "output_tokens_per_second": tokens / seconds,
        "mean_tpot_ms": mean(durations),
        "p90_tpot_ms": p90,
        "per_request": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", type=Path)
    parser.add_argument("streams", type=Path)
    args = parser.parse_args()
    try:
        window = json.loads(args.window.read_text(encoding="utf-8"))
        with args.streams.open(encoding="utf-8") as source:
            result = summarize(window, (json.loads(line) for line in source if line.strip()))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Invalid decode window or stream data: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
