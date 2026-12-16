"""Validate and project a user-supplied, data-only model onto the Atlas schema."""
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

COLORS = {"blue", "teal", "mint", "purple", "pink", "gold"}
ART = {"text", "vision", "fuse", "encoder", "decoder", "loop", "out", "draft"}
ICONS = {"layers", "graph", "grid", "chip", "cache", "wave", "vision", "bolt",
         "token", "output", "input", "cube", "search", "sliders", "spark", "square"}


def require(condition, field):
    if not condition:
        raise ValueError(field)


def unique_object(entries):
    obj = {}
    for key, value in entries:
        require(key not in obj, f"重复字段 {key}")
        require(key not in {"__proto__", "constructor", "prototype"}, f"保留字段 {key}")
        obj[key] = value
    return obj


def text(value, field):
    require(isinstance(value, str) and value.strip(), f"{field} 应为非空字符串")
    return value


def url(value, field):
    parsed = urlsplit(text(value, field))
    require(parsed.scheme == "https" and parsed.hostname and not parsed.username
            and not parsed.password and not any(x.isspace() for x in value), f"{field} 应为 HTTPS 链接")
    return value


def table(value, field, width=2, *, empty=False):
    require(isinstance(value, list) and (empty or value), f"{field} 缺少列表")
    for row in value:
        require(isinstance(row, list) and len(row) == width, f"{field} 每项需要 {width} 列")
        for cell in row:
            text(cell, field)
    return value


def links(rows, field, *, empty=False):
    for _, address in table(rows, field, empty=empty):
        url(address, field)
    return rows


def named_objects(data, field):
    require(isinstance(data, dict) and data, f"{field} 需要非空对象")
    for key, obj in data.items():
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", key) and isinstance(obj, dict),
                f"{field}.{key} 需要英文标识和对象")
    return data


def read_spec(data):
    require(isinstance(data, dict), "顶层应为 JSON 对象")
    spec = {k: text(data.get(k), k) for k in ("id", "name", "summary", "about")}
    spec["series"] = text(data.get("series", spec["name"]), "series").strip()
    if "atlasPublic" in data:
        require(isinstance(data["atlasPublic"], bool), "atlasPublic 必须为布尔值")
        spec["atlasPublic"] = data["atlasPublic"]
    if "released" in data:
        value = text(data["released"], "released")
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value), "released 需为 YYYY-MM-DD")
        try:
            spec["released"] = date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ValueError("released 需为有效的日历日期") from exc
    require(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", spec["id"]), "id 应使用小写英文、数字、点或连接号")
    spec["metrics"] = table(data.get("metrics"), "metrics", 3)
    require(len(spec["metrics"]) == 6, "metrics 需要六项，未披露的参数可用其他已知指标替代")
    spec["links"] = links(data.get("links"), "links")
    spec["config"] = data.get("config", {})
    require(isinstance(spec["config"], dict), "config 应为对象")
    spec["symbols"] = data.get("symbols", {})
    require(isinstance(spec["symbols"], dict), "symbols 应为对象")
    for k, v in spec["symbols"].items():
        require(isinstance(v, list) and len(v) == 2 and isinstance(v[0], (int, float, str)), f"symbols.{k}")
        text(v[1], f"symbols.{k}")
    spec["weightNote"] = text(data.get("weightNote", "本图谱只列出有依据的张量形状，未附完整分片索引。"), "weightNote")
    spec["facts"] = table(data.get("facts", []), "facts", empty=True)
    spec["bands"] = []
    total = 0
    bands = data.get("bands", [])
    require(isinstance(bands, list), "bands 应为数组")
    for i, band in enumerate(bands):
        require(isinstance(band, dict), f"bands[{i}] 应为对象")
        count = band.get("count")
        require(type(count) is int and count > 0, f"bands[{i}].count 应为正整数")
        color = band.get("color", "blue")
        require(isinstance(color, str) and color in COLORS, f"bands[{i}].color 不支持此颜色")
        b = {k: text(band.get(k), f"bands[{i}].{k}") for k in ("name", "mode", "note")}
        spec["bands"].append(dict(b, color=color, **{"from": total, "to": total + count - 1}))
        total += count


    views = named_objects(data.get("views"), "views")
    modules = named_objects(data.get("modules"), "modules")
    require("overview" in views, "缺少 overview 视图")
    require(not bands or "layer" in views, "提供 bands 时需提供 layer 视图")
    spec["modules"] = {}
    for key, entry in modules.items():
        m = {k: text(entry.get(k), f"{key}.{k}") for k in ("title", "en", "desc", "code")}
        for k in ("rows", "ins", "outs", "eqs"):
            m[k] = table(entry.get(k), f"{key}.{k}")
        m["links"] = links(entry.get("links", []), f"{key}.links", empty=True)
        for k, fallback, choices in (("art", "encoder", ART), ("ic", "layers", ICONS), ("tone", "blue", COLORS)):
            value = text(entry.get(k, fallback), f"{key}.{k}")
            require(value in choices, f"{key}.{k} 不支持 {value}")
            m[k] = value
        for k in ("open", "note"):
            if k in entry:
                m[k] = text(entry[k], f"{key}.{k}")
        if "open" in m:
            require(m["open"] in views and m["open"] != "overview", f"{key}.open 需要有效的子视图 ID")
        if "range" in entry:
            r = entry["range"]
            require(isinstance(r, list) and len(r) == 2 and all(type(x) is int for x in r)
                    and 0 <= r[0] <= r[1] < total, f"{key}.range 超出调度表")
            m["range"] = r
        spec["modules"][key] = m

    spec["views"] = {}
    seen = set()
    modes = {b["mode"] for b in spec["bands"]}
    for key, view in views.items():
        layered = view.get("layered", key == "layer")
        require(type(layered) is bool and (not layered or (total and key != "overview")), f"{key}.layered 需要层配置")
        require(key != "layer" or layered, "layer 视图需要 bands")
        page = {"title": text(view.get("title"), key + ".title"), "layered": layered}
        rows = view.get("rows")
        variants = view.get("variants", {})
        require(isinstance(variants, dict) and (not variants or (layered and variants.keys() <= modes)),
                f"{key}.variants 的键应与 bands 中的 mode 匹配")
        start = view.get("start")
        for layout in [rows, *variants.values()]:
            require(isinstance(layout, list) and layout, f"{key}.rows 需要节点行")
            ids = []
            for row in layout:
                require(isinstance(row, list) and len(row) in (1, 2), f"{key} 每行允许一个或两个节点")
                for node in row:
                    require(isinstance(node, str) and node in modules, f"{key} 缺少模块 {node}")
                    ids.append(node)
            require(len(set(ids)) == len(ids), f"{key} 中存在重复节点")
            seen.update(ids)
            if start is None:
                start = ids[0]
            require(start in ids, f"{key} 的所有布局都需要包含起始节点 {start}")
        spec["views"][key] = dict(page, start=start, rows=rows, variants=variants)
    require(seen == set(modules), f"存在未展示的模块 {sorted(set(modules) - seen)}")
    return spec


def load_model(path: Path):
    try:
        return read_spec(json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object))
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
