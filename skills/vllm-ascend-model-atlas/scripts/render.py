#!/usr/bin/env python3
"""Build a self-contained Model Atlas or a static site with an optional Atlas plugin."""
import argparse
import base64
import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

# Reading this skill should leave the installation directory unchanged.
sys.dont_write_bytecode = True
from atlas_spec import load_model

ASSETS = Path(__file__).resolve().parents[1] / "assets"
VENDOR = ASSETS / "vendor"
BUILTINS = {
    "DeepSeek-V4.1-Flash": ("deepseek", "deepseek"),
    "DeepSeek-V4-Pro": ("deepseek4", "deepseek"),
    "DeepSeek-V4-Flash": ("deepseek4", "deepseek"),
    "Qwen4-35B-A3B": ("qwen", "qwen"),
    "Qwen3.8-Flash-Next": ("qwen", "qwen"),
    "Kimi K3.1 Pro": ("kimi", "kimi"),
    "GLM-5.4": ("glm54", "glm"),
    "GLM-5.3-Flash": ("glm53", "glm"),
    "GLM-5.3": ("glm53", "glm"),
    "MiMo-V2.6-Flash": ("mimo", "mimo"),
    "MiMo-V2.6-Pro": ("mimo", "mimo"),
    "MiniMax M4": ("minimax4", "minimax"),
    "MiniMax-M3.1-Flash": ("minimax31", "minimax"),
    "Step 5": ("step5", "stepfun"),
}
LICENSES = ["license-icons", "Inter/LICENSE", "Plex/LICENSE", "katex/LICENSE"]
PLUGIN = ("atlas.js", "atlas.css", "panel.js", "client.js", "study.js", "format.js", "compare.js", "agent.js", "library.js")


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
    name = name.strip().rstrip("/").split("/")[-1].casefold()
    return re.sub(r"[-_\s]+", "", name)


def api_origin(value):
    """An origin only. Never take a password, an API key, or a signed URL."""
    try:
        url = urlsplit(value)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (url.scheme == "https" or (local and url.scheme == "http")) and (
            url.hostname and not url.netloc.endswith(":") and url.port != 0 and url.path in {"", "/"}
            and re.fullmatch(r"[a-zA-Z0-9.\[\]:-]+", url.netloc)
            and value.rstrip("/") == url.scheme + "://" + url.netloc
        ):
            return url.scheme + "://" + url.netloc
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("请使用不含凭据、路径或查询参数的 HTTPS 服务源地址，本地回环可使用 HTTP")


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
    loaded = set()
    for name in names:
        model = models[name]
        if "spec" in model:
            data = encode_data(model["spec"])
            scripts.append(script("extra", "registerAtlasData(JSON.parse(" + encode_data(data) + "));"))
            continue
        folder = ASSETS / "models" / model["folder"]
        # Some checkpoint pairs share code and metadata. Load their module only once.
        if folder in loaded:
            continue
        loaded.add(folder)
        if model["logo"] == "deepseek" and "LICENSE-deepseek.txt" not in license_paths:
            license_paths.append("LICENSE-deepseek.txt")
        if (folder / "data.js").is_file():
            scripts.append(script("data", read(folder / "data.js")))
        scripts.append(script("model", read(folder / "model.js")))
    ids = [models[name]["id"] for name in names]
    scripts.append(script("selection", "selectAtlasModels(" + encode_data(ids) + ");"))
    scripts.append(script("app", read(ASSETS / "app.js")))
    if options.site:
        enabled = "true" if options.assistant_api else "false"
        origin = html.escape(options.assistant_api or "", quote=True)
        scripts.append(f'<script src="./plugins/atlas/atlas.js" data-enabled="{enabled}" data-api="{origin}"></script>')
    values = {
        "title": html.escape(focus),
        "icon": logos[models[focus]["logo"]],
        "styles": stylesheet(VENDOR / "katex/katex.min.css") + "\n" + stylesheet(ASSETS / "style.css"),
        "scripts": "\n".join(scripts),
        "licenses": "\n\n".join(f"{f}\n{read(VENDOR / f)}" for f in license_paths),
    }
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], read(ASSETS / "template.html"))
    return page


def write_output(dest, page, site, force):
    files = {dest: page.encode("utf-8")}
    if site:
        plugin = Path("plugins/atlas")
        for name in PLUGIN:
            files[dest.parent / plugin / name] = (ASSETS / plugin / name).read_bytes()
    # Check the complete set before changing an existing site.
    for path in files:
        if path.is_symlink() or (site and any(p.is_symlink() for p in path.parents
                                             if p.is_relative_to(dest.parent))):
            raise ValueError(f"输出目标不能是符号链接: {path}")
        if path.exists() and (not force or not path.is_file()):
            raise FileExistsError(17, "输出已存在", str(path))
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb" if force else "xb") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description="生成可直接在浏览器打开的离线模型架构图谱。")
    parser.add_argument("--model", help="默认打开的模型名、ID 或机构/模型名")
    parser.add_argument("--add", action="append", type=Path, default=[], metavar="FILE.json",
                        help="追加工作区中的模型说明，可重复指定")
    parser.add_argument("--only", action="store_true", help="HTML 只包含选定模型")
    parser.add_argument("--list", action="store_true", help="列出可用模型，不写入文件")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-o", "--output", type=Path, help="HTML 输出文件，默认在当前目录生成")
    output.add_argument("--site", type=Path, metavar="DIR", help="生成 index.html 和独立的 plugins/atlas 目录")
    parser.add_argument("--assistant-api", type=api_origin, metavar="ORIGIN",
                        help="为 --site 启用兼容 Atlas 协议的问答服务，默认禁用")
    parser.add_argument("--force", action="store_true", help="替换已有的同名输出文件")
    args = parser.parse_args()
    if args.assistant_api and not args.site:
        parser.error("--assistant-api 只适用于 --site，离线单文件不加载助手")
    models = {name: {"folder": folder, "logo": logo, "id": name.lower().replace(" ", "-")}
              for name, (folder, logo) in BUILTINS.items()}
    names = {model_key(n): n for n in models}
    additions = []
    for path in args.add:
        spec = load_model(path)
        name = spec["name"]
        for key in {model_key(name), model_key(spec["id"])}:
            if key in names:
                parser.error(f"{path} 与现有模型重名或 ID 冲突: {names[key]}")
            names[key] = name
        models[name] = {"id": spec["id"], "logo": "example", "spec": spec}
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
    path = args.site / "index.html" if args.site else args.output or Path(slug + "-Atlas.html")
    dest = path.expanduser().absolute()
    if dest.suffix.lower() not in {".html", ".htm"}:
        parser.error("输出文件名应以 .html 或 .htm 结尾")
    content = build(args, focus, models)
    write_output(dest, content, args.site, args.force)
    print(f"{focus} · {1 if args.only else len(models)} 个模型\n{dest}")
    if args.site:
        print("Atlas 插件已启用，请通过 HTTPS 或本地回环地址访问。" if args.assistant_api else "Atlas 插件默认关闭。")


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
