"""Terminal commands. Desktop startup loads no training, dataset or GUI modules."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import traceback

from ..assets import CLASSIFIERS, MODEL_DIR, ROOT, verify_models
from ..catalog import load_outfits

TRAINING = {
    "train": "训练候选模型", "evaluate": "评测静态图或视频", "compare": "对比两个模型版本",
    "benchmark": "实测推理耗时", "promote": "校验或启用候选版本",
}


def parser():
    cli = argparse.ArgumentParser(prog="asoul", description="A-SOUL 成员与服装识别")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="校验模型和服装表，显示推理后端")
    image = commands.add_parser("predict", help="识别图片")
    image.add_argument("image", type=Path)
    image.add_argument("--include-rejected", action="store_true", help="保留未识别的人框")
    video = commands.add_parser("video", help="逐帧识别本地视频或流地址")
    video.add_argument("source")
    video.add_argument("--start", type=float, default=0, help="开始秒数")
    video.add_argument("--seconds", type=float, help="处理秒数")
    video.add_argument("--frame-only", action="store_true")
    screen = commands.add_parser("screen", help="实时识别主显示器画面（Windows、macOS）")
    screen.add_argument("--frames", type=int, default=0, help="识别指定帧数，默认持续运行")
    commands.add_parser("worker", help="桌面应用的 JSON 行协议")
    if (Path(__file__).parent / "developer.py").exists():
        from .developer import configure
        configure(commands)
        for name, help_text in TRAINING.items():
            commands.add_parser(name, help=help_text)
    return cli


def _screen(count):
    from ..live import Live
    from ..pipeline import Pipeline
    from ..screen_capture import MonitorCapture

    # A finite run must return classifications even if there is no next frame.
    live = Live(Pipeline(), asynchronous=not count, temporal=count != 1)
    monitor = MonitorCapture()
    try:
        i = 0
        while not count or i < count:
            image = monitor.grab()
            yield dict(width=image.shape[1], height=image.shape[0], people=live.update(image))
            i += 1
    finally:
        monitor.close()
        live.close()


def _runtime(args, output):
    if args.command == "worker":
        try:
            from ..live import worker
        except (ImportError, OSError):
            if os.environ.get("ZV_DESKTOP") != "1":
                raise
            traceback.print_exc()
            print(json.dumps({"error": "无法加载识别组件，请检查安装目录与运行日志。"}), file=output, flush=True)
            return 1
        worker(output)
        return 0
    if args.command == "doctor":
        import onnxruntime as ort
        models = list(verify_models())
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(MODEL_DIR / CLASSIFIERS[0]), options, providers=["CPUExecutionProvider"])
        meta = session.get_modelmeta().custom_metadata_map
        result = dict(root=str(ROOT), models=models, providers=ort.get_available_providers(),
                      outfits=len(load_outfits()), model_outfits=len(json.loads(meta["pairs"])),
                      open_set="open_set" in meta, runtime=ort.__version__)
        print(json.dumps(result, ensure_ascii=False, indent=2), file=output)
        return 0
    if args.command == "predict":
        from ..pipeline import Pipeline
        from ..data import rgb
        stream = [Pipeline().predict(rgb(args.image), include_rejected=args.include_rejected)]
    elif args.command == "video":
        from ..video import stream_predictions
        stream = stream_predictions(args.source, start=args.start, duration=args.seconds, temporal=not args.frame_only)
    else:
        stream = _screen(args.frames)
    for record in stream:
        print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cli = parser()
    try:
        if argv and argv[0] in TRAINING and (Path(__file__).parent / "developer.py").exists():
            from ..training.cli import main as train
            return train(argv)
        args = cli.parse_args(argv)
        if args.command == "video" and (args.start < 0 or (args.seconds is not None and args.seconds <= 0)):
            cli.error("请检查开始时间与时长")
        if args.command == "screen" and args.frames < 0:
            cli.error("--frames 必须大于等于 0")
        if args.command in ("doctor", "predict", "video", "screen", "worker"):
            out = sys.stdout
            with redirect_stdout(sys.stderr):
                return _runtime(args, out)
        from .developer import run
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as exc:
        if os.environ.get("ZV_DESKTOP") == "1":
            raise
        cli.exit(1, f"{exc}\n")
