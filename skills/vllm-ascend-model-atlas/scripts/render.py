#!/usr/bin/env python3
"""Generate an offline Model Atlas from built-in models and optional JSON descriptions."""
import argparse
import base64
import html
import json
import re
import sys
from pathlib import Path

# Reading this skill should leave the installation directory unchanged.
sys.dont_write_bytecode = True
from atlas_spec import load_model

ASSETS = Path(__file__).resolve().parents[1] / "assets"
VENDOR = ASSETS / "vendor"
BUILTINS = {
    "DeepSeek-V4.1-Flash": ("deepseek", "deepseek"),
    "GLM-5.4": ("glm54", "glm"),
    "MiniMax-M3.1-Flash": ("minimax31", "minimax"),
}
LICENSES = ["license-icons", "Inter/LICENSE", "Plex/LICENSE", "katex/LICENSE"]


def read(path):
    return path.read_text(encoding="utf-8-sig")


def uri(path, media):
    return "data:" + media + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def stylesheet(path):
    # Keep WOFF2 only. The upstream KaTeX CSS also references WOFF and TTF fallbacks.
    def font(match):
        return 'url(' + uri(path.parent / match[1], "font/woff2") + ') format("woff2")'

    css = re.sub(r"""url\(([^)]+\.woff2)\) format\(["']woff2["']\)(?:,url\([^)]+\) format\([^)]+\))*""",
                 font, read(path))
    if re.search(r"url\((?!data:|#)", css):
        raise ValueError(f"外部样式资源未内嵌: {path.name}")
    return css


def script(name, source):
    safe = re.sub(r"</script", lambda m: r"<\/script", source, flags=re.I)
    return f'<script data-atlas="{name}">\n{safe}\n</script>'


def encode_data(obj):
    # JSON is data, never a fragment of executable source.
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def model_key(name):
    # Accept a hub repository name and case variants, but preserve version suffixes.
    return name.strip().rstrip("/").split("/")[-1].casefold()


def build(options, focus, models):
    names = [focus] if options.only else [focus] + [n for n in models if n != focus]
    logo_names = {models[n]["logo"] for n in names} | {"example", "huggingface"}
    logos = {name: uri(VENDOR / (name + ".svg"), "image/svg+xml") for name in sorted(logo_names)}
    scripts = [
        script("katex", read(VENDOR / "katex/katex.min.js")),
        script("logos", "const embeddedLogos=" + encode_data(logos) + ";"),
        script("icons", read(ASSETS / "icons.js")),
        script("registry", read(ASSETS / "registry.js")),
    ]
    if any("spec" in models[n] for n in names):
        scripts.append(script("custom", read(ASSETS / "custom.js")))
    license_paths = list(LICENSES)
    for name in names:
        model = models[name]
        if "spec" in model:
            data = encode_data(model["spec"])
            scripts.append(script("extra", "registerAtlasData(JSON.parse(" + encode_data(data) + "));"))
            continue
        folder = ASSETS / "models" / model["folder"]
        if model["folder"] == "deepseek":
            license_paths.append("LICENSE-deepseek.txt")
        if (folder / "data.js").is_file():
            scripts.append(script("data", read(folder / "data.js")))
        scripts.append(script("model", read(folder / "model.js")))
    scripts.append(script("app", read(ASSETS / "app.js")))
    values = {
        "title": html.escape(focus),
        "icon": logos[models[focus]["logo"]],
        "styles": stylesheet(VENDOR / "katex/katex.min.css") + "\n" + stylesheet(ASSETS / "style.css"),
        "scripts": "\n".join(scripts),
        "licenses": "\n\n".join(f"{f}\n{read(VENDOR / f)}" for f in license_paths),
    }
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], read(ASSETS / "template.html"))
    return page


def main():
    parser = argparse.ArgumentParser(description="生成可直接在浏览器打开的离线模型架构图谱。")
    parser.add_argument("--model", help="默认打开的模型名、ID 或机构/模型名")
    parser.add_argument("--add", action="append", type=Path, default=[], metavar="FILE.json",
                        help="追加工作区中的模型说明，可重复指定")
    parser.add_argument("--only", action="store_true", help="HTML 只包含选定模型")
    parser.add_argument("--list", action="store_true", help="列出可用模型，不写入文件")
    parser.add_argument("-o", "--output", type=Path, help="HTML 输出文件，默认在当前目录生成")
    parser.add_argument("--force", action="store_true", help="替换指定的已有 HTML")
    args = parser.parse_args()
    models = {name: {"folder": folder, "logo": logo} for name, (folder, logo) in BUILTINS.items()}
    names = {model_key(n): n for n in models}
    additions = []
    for path in args.add:
        spec = load_model(path)
        name = spec["name"]
        for key in {model_key(name), model_key(spec["id"])}:
            if key in names:
                parser.error(f"{path} 与现有模型重名或 ID 冲突: {names[key]}")
            names[key] = name
        models[name] = {"logo": "example", "spec": spec}
        additions.append(name)
    if args.list:
        print("\n".join(models))
        return
    if args.model:
        focus = names.get(model_key(args.model))
        if not focus:
            parser.error(f"未找到 {args.model}。可用模型: {', '.join(models)}。新型号请用 --add FILE.json。")
    elif len(additions) == 1:
        focus = additions[0]
    else:
        parser.error("请使用 --model 指定要打开的模型，或用 --list 查看模型列表。")
    slug = re.sub(r"[^\w.-]+", "-", focus).strip(".-") or "Model"
    dest = (args.output or Path(slug + "-Atlas.html")).expanduser().absolute()
    if dest.suffix.lower() not in {".html", ".htm"}:
        parser.error("输出文件名应以 .html 或 .htm 结尾")
    if dest.is_symlink():
        parser.error("请选择普通文件作为输出路径")
    content = build(args, focus, models)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w" if args.force else "x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    print(f"{focus} · {1 if args.only else len(models)} 个模型\n{dest}")


if __name__ == "__main__":
    # A successful export must not fail while printing a Chinese name to a Windows pipe.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        main()
    except FileExistsError as error:
        sys.exit(f"输出已存在，请改用其他文件名或指定 --force: {error.filename}")
    except (ValueError, OSError) as error:
        sys.exit(f"生成失败: {error}")
