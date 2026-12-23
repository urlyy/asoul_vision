"""Commands for a source checkout. This module is omitted from the desktop bundle."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

from ..assets import PROJECT, ROOT, MODEL_DIR, digest, download_models, read_manifest, verify_models


def configure(commands):
    models = commands.add_parser("models", help="管理本地模型").add_subparsers(dest="action", required=True)
    models.add_parser("list", help="查看文件与大小")
    models.add_parser("verify", help="校验完整性及模型组合")
    download = models.add_parser("download", help="获取与清单匹配的权重")
    source = download.add_mutually_exclusive_group()
    source.add_argument("--repo", help="魔搭公开仓库 owner/name，默认使用项目仓库")
    source.add_argument("--base-url", help="包含六个文件的镜像 URL")
    source.add_argument("--sam", action="store_true", help="只下载标注台用的 SAM 2.1")
    label = commands.add_parser("annotate", help="启动标注台和已通过画廊")
    data = commands.add_parser("dataset", help="同步和检查本地数据集").add_subparsers(dest="action", required=True)
    sync = data.add_parser("sync", help="同步已通过画廊和训练清单")
    sync.add_argument("--dry-run", action="store_true")
    compose = data.add_parser("compose", help="将全画廊用作训练集，搭配独立校准集")
    compose.add_argument("--validation", required=True, type=Path, help="单独标注、同步后的完整独立画面库")
    compose.add_argument("--output", required=True, type=Path, help="新训练集输出目录")
    check = data.add_parser("check", help="核对全库原图、蒙版和标注")
    site = commands.add_parser("site", help="构建静态服装图鉴")
    site.add_argument("--output", type=Path, default=PROJECT / "dist/site")
    site.add_argument("--refresh", action="store_true", help="从本地数据集更新计数和缺失缩略图")
    site.add_argument("--serve", action="store_true", help="刷新并构建图鉴，在 http://127.0.0.1:4173/ 预览")
    for cmd in (label, sync, check, compose, site):
        cmd.add_argument("--dataset", type=Path, default=ROOT / "dataset")


def _sam():
    repo = "cstr/sam2.1-hiera-tiny-ONNX/resolve/12bdf0f712731bd0b52ccbff807683ce49b726b9"
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    hashes = {"encoder.onnx": "4fda6e68561e27808cedffa8689749a622bba5f11ba66f4ca4e3a8a9f6360db5",
              "decoder.onnx": "0ae944e08e55814c19afa4d143ef07b1a3dbad2decd77c15ec3ab220b9f57247"}
    folder = MODEL_DIR / "sam"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for name, expected in hashes.items():
            local = folder / name
            if local.is_file() and digest(local) == expected:
                continue
            part = Path(tmp) / name
            with urlopen(f"{endpoint}/{repo}/{name}?download=true", timeout=180) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if digest(part) != expected:
                raise ValueError(f"SAM 校验失败 {name}")
            part.replace(local)
    return str(folder)


def _models(args):
    if args.action == "list":
        return {name: {"present": (MODEL_DIR / name).is_file(), **spec} for name, spec in read_manifest().items()}
    if args.action == "download":
        if args.sam:
            return _sam()
        if args.base_url:
            download_models(args.base_url)
        else:
            try:
                return verify_models()
            except (OSError, ValueError):
                sys.path.insert(0, str(PROJECT))
                from tools.modelscope_models import MODEL_REPO, download
                download(args.repo or MODEL_REPO, MODEL_DIR)
    return verify_models()


def run(args):
    if args.command == "annotate":
        from ..annotation import run as annotate
        try:
            return annotate(args.dataset)
        except ModuleNotFoundError as exc:
            if exc.name == "PySide6":
                raise RuntimeError("请使用 uv run --group annotation asoul annotate") from exc
            raise
    if args.command == "site":
        sys.path.insert(0, str(PROJECT))
        from tools import build_site
        if args.refresh or args.serve:
            from tools import gallery
            gallery.build(args.dataset, PROJECT / "site/media")
        build_site.build(args.output)
        print(args.output)
        if args.serve:
            from functools import partial
            from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

            handler = partial(SimpleHTTPRequestHandler, directory=args.output)
            with ThreadingHTTPServer(("127.0.0.1", 4173), handler) as server:
                print("本地图鉴 http://127.0.0.1:4173/ （按 Ctrl+C 停止）", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        return 0
    if args.command == "dataset":
        from ..dataset.sync import check_dataset, sync_dataset
        if args.action == "compose":
            from ..dataset.compose import compose_dataset
            result = compose_dataset(args.dataset, args.validation, args.output)
        elif args.action == "check":
            result = check_dataset(args.dataset)
        else:
            result = sync_dataset(args.dataset, dry_run=args.dry_run)
    else:
        result = _models(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
