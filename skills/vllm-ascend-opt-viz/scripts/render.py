#!/usr/bin/env python3
"""Validate an optimization report and embed its data in a standalone HTML file."""

import argparse
import csv
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "report.html"
MARKER = "__OPT_VIZ_DATA__"
# Only these columns are carried into the report. Absolute device timestamps
# are subtracted as Decimals before conversion to JS-safe relative times.
COLUMNS = {
    "start": "Start Time(us)", "dur": "Duration(us)", "name": "Name",
    "stream": "Stream ID", "task": "Task ID", "input": "Input Shapes",
    "output": "Output Shapes", "dtype": "Input Data Types",
    "out_dtype": "Output Data Types", "format": "Input Formats",
    "core": "Accelerator Core", "layer": "Layer", "comm": "HCCL",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def fields(obj, names, where):
    require(isinstance(obj, dict), f"{where} must be an object")
    for field in names.split():
        require(string(obj.get(field)), f"{where}.{field} requires non-empty text")


def seq(obj, key, where, required=False):
    values = obj.get(key, [])
    require(isinstance(values, list) and (values or not required),
            f"{where}.{key} must be {'a non-empty' if required else 'an'} array")
    return values


def texts(obj, key, where, required=False):
    values = seq(obj, key, where, required)
    require(all(map(string, values)), f"{where}.{key} requires text entries")
    return values


def indexed(obj, key, names, required=False):
    entries = {}
    for i, entry in enumerate(seq(obj, key, "report", required)):
        where = f"{key}[{i}]"
        fields(entry, "id " + names, where)
        uid = entry["id"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", uid) and uid not in entries,
                f"{where} invalid or duplicate id: {uid}")
        entries[uid] = entry
    return entries


def csv_rows(path, columns):
    require(isinstance(columns, dict) and set(columns) <= set(COLUMNS)
            and all(map(string, columns.values())), f"{path.name}: invalid columns")
    mapping = {**COLUMNS, **columns}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        for k in {"start", "dur", "name", "stream", *columns}:
            require(mapping[k] in headers, f"{path.name} missing column {mapping[k]!r}")
        for row in reader:
            yield {k: row[v].strip() for k, v in mapping.items() if row.get(v)}


def trace_data(trace, root):
    uid = trace["id"]
    require(("csv" in trace) != ("events" in trace), f"{uid}: use csv or events")
    if "csv" in trace:
        fields(trace, "csv", uid)
        path = root / trace.pop("csv")
        rows = csv_rows(path, trace.pop("columns", {}))
        trace["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        rows = seq(trace, "events", uid, True)
    events = []
    for i, row in enumerate(rows):
        where = f"{uid}.events[{i}]"
        fields(row, "name", where)
        require(string(row.get("stream")) or type(row.get("stream")) is int,
                f"{where} missing stream")
        try:
            start, dur = (Decimal(str(row.get(k))) for k in ("start", "dur"))
        except InvalidOperation as exc:
            raise ValueError(f"{where}: invalid time in µs") from exc
        require(start.is_finite() and dur.is_finite() and dur >= 0,
                f"{where}: invalid start or duration")
        event = {k: str(row[k]) for k in COLUMNS if row.get(k) is not None}
        event.update(start=start, dur=float(dur))
        events.append(event)
    require(events, f"{uid}: empty trace")
    events.sort(key=lambda e: e["start"])
    origin = events[0]["start"]
    for event in events:
        event["start"] = float(event["start"] - origin)
    trace["events"] = events


def prepare_result(row, i, items, sources):
    where = f"results[{i}]"
    fields(row, "name set scope unit source direction", where)
    require(row["source"] in sources, f"{where} unknown source")
    require("item" not in row or row["item"] in items, f"{where} unknown item")
    direction = row["direction"]
    basis = row.setdefault("basis", "none")
    require(direction in ("up", "down", "neutral"), f"{where} invalid direction")
    require(basis in ("fixed", "limit", "scale", "none"), f"{where} invalid basis")
    require(basis != "scale" or direction == "neutral", f"{where} scale requires neutral")
    require(type(row.get("featured", False)) is bool, f"{where} invalid featured")
    if "status" in row:
        fields(row, "status", where)
    a, b = row.get("before"), row.get("after")
    for n in (a, b):
        require(n is None or (type(n) in (int, float) and math.isfinite(n) and n >= 0),
                f"{where} requires finite non-negative numbers or null")
    require(a is not None or b is not None, f"{where} missing both values")
    if basis in ("none", "limit") or not a or b is None:
        fields(row, "note", where)
    comparable = basis != "none" and a is not None and a > 0 and b is not None
    row["change"] = (b / a - 1) * 100 if comparable else None
    require(not row.get("featured") or comparable, f"{where} cannot feature an unpaired result")


def prepare(data, root):
    fields(data, "title summary", "report")
    texts(data, "tags", "report")
    texts(data, "limits", "report", True)
    for step in seq(data, "path", "report"):
        fields(step, "name", "path")
    sources = indexed(data, "sources", "label detail", True)
    for source in sources.values():
        if "url" in source:
            fields(source, "url", source["id"])
            url = urlsplit(source["url"])
            require(url.scheme in ("http", "https") and url.hostname and url.username is None,
                    f"{source['id']}: expected an http(s) source URL without credentials")
    traces = indexed(data, "traces", "label source")
    for trace in traces.values():
        require(trace["source"] in sources, f"{trace['id']} unknown source")
        trace_data(trace, root)
    items = indexed(data, "items", "group phase title why evidence proof", True)
    for uid, item in items.items():
        refs = texts(item, "sources", uid, True)
        require(set(refs) <= sources.keys(), f"{uid} unknown source")
        for side in ("before", "after"):
            texts(item, side, uid)
        for block in seq(item, "code", uid):
            fields(block, "path diff", uid + ".code")
            require("mark" not in block or
                    (string(block["mark"]) and block["mark"] in block["diff"]),
                    f"{uid} mark not in diff")
        for example in seq(item, "examples", uid):
            fields(example, "label text", uid + ".examples")
        for focus in seq(item, "focus", uid):
            fields(focus, "trace match", uid + ".focus")
            require(focus["trace"] in traces, f"{uid} unknown trace")
            events = traces[focus["trace"]]["events"]
            focus["hits"] = [
                i for i, event in enumerate(events)
                if focus["match"].lower() in event["name"].lower()
                and all(k not in focus or event.get(k) == str(focus[k])
                        for k in ("stream", "layer", "dtype", "input"))
            ]
            require(focus["hits"], f"{uid} no tasks match {focus['match']!r}")
        require(type(item.get("aligned", False)) is bool, f"{uid} invalid aligned")
        if item.get("aligned"):
            require(len(item.get("focus", [])) == 2, f"{uid} aligned requires two windows")
    for i, row in enumerate(seq(data, "results", "report")):
        prepare_result(row, i, items, sources)
    return data


def render(data, template):
    require(template.count(MARKER) == 1, f"template needs one {MARKER}")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # HTML recognizes a closing script tag even inside an application/json node.
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return template.replace(MARKER, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    args = parser.parse_args()
    try:
        require(args.output.suffix.lower() == ".html", "output must end in .html")
        require(args.output.resolve() not in (args.input.resolve(), args.template.resolve()),
                "choose an output separate from the input and template")
        data = prepare(json.loads(args.input.read_text(encoding="utf-8-sig")), args.input.parent)
        html = render(data, args.template.read_text(encoding="utf-8"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html, encoding="utf-8")
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    count = sum(len(t["events"]) for t in data.get("traces", []))
    print(f"{args.output.resolve()} | {len(data['items'])} items | "
          f"{len(data.get('results', []))} results | {count} events")


if __name__ == "__main__":
    main()
