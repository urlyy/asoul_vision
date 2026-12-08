import argparse
import json
from pathlib import Path
from .assets import ROOT


def main():
    p=argparse.ArgumentParser(prog="asoul_vision")
    commands=p.add_subparsers(dest="command",required=True)
    commands.add_parser("fetch",help="Download and verify pretrained ONNX encoders")
    predict=commands.add_parser("predict")
    predict.add_argument("image",type=Path)
    predict.add_argument("--snapshot",type=Path,default=ROOT/"models/wardrobe.npz")
    for name in ("train","evaluate"):
        sub=commands.add_parser(name)
        sub.add_argument("--dataset",type=Path,default=ROOT/"dataset")
        sub.add_argument("--cache",type=Path,default=ROOT/".private/features")
        sub.add_argument("--snapshot",type=Path,default=ROOT/".private/evaluation.npz")
        if name=="train":
            sub.add_argument("--augment", action="store_true")
            sub.add_argument("--production",action="store_true",help="Enroll all approved data after calibration")
    worker_command=commands.add_parser("worker",help="JSON screen stream over stdin/stdout")
    worker_command.add_argument("--snapshot",type=Path)
    screen=commands.add_parser("screen",help="Stream screen-space person detections as JSON lines")
    screen.add_argument("--frames",type=int,default=0,help="Stop after N frames; 0 streams until interrupted")
    screen.add_argument("--snapshot",type=Path)
    video=commands.add_parser("video",help="Recognize a video file or a direct video-stream URL")
    video.add_argument("source",help="Local file, HTTP(S), RTSP or RTMP stream")
    video.add_argument("--snapshot",type=Path,default=ROOT/"models/wardrobe.npz")
    video.add_argument("--start",type=float,default=0.,help="Start time in seconds for a local video")
    video.add_argument("--seconds",type=float,help="Stop after this many seconds of input")
    video.add_argument("--frame-only",action="store_true",help="Disable aggregation of outfit evidence")
    a=p.parse_args()
    if a.command=="worker":
        import os
        import sys
        import traceback
        from contextlib import redirect_stdout
        output=sys.stdout
        with redirect_stdout(sys.stderr):
            try:
                from .live import worker
            except (ImportError, OSError) as exc:
                if os.environ.get("ZV_DESKTOP") != "1":
                    raise
                traceback.print_exc()
                if "DLL" in str(exc).upper():
                    message = ("无法加载识别组件的 DLL。请确认已安装 Microsoft Visual C++ "
                               "v14 x64 运行库。日志中有失败组件的名称。")
                else:
                    message = "无法加载识别组件。请重新安装 App，详细原因见日志。"
                print(json.dumps({"error": message}), file=output, flush=True)
                raise SystemExit(1) from exc
            worker(output, a.snapshot)
    elif a.command=="video":
        import sys
        from contextlib import redirect_stdout
        from .video import stream_predictions
        if a.start < 0 or (a.seconds is not None and a.seconds <= 0):
            p.error("video start must be non-negative and duration must be positive")
        output=sys.stdout
        with redirect_stdout(sys.stderr):
            try:
                for frame in stream_predictions(a.source,a.snapshot,start=a.start,duration=a.seconds,
                                                temporal=not a.frame_only):
                    print(json.dumps(frame,ensure_ascii=False),file=output,flush=True)
            except KeyboardInterrupt:
                pass
    elif a.command=="screen":
        import sys
        from contextlib import redirect_stdout
        from .live import Live, grab
        from .pipeline import Pipeline
        output=sys.stdout
        with redirect_stdout(sys.stderr):
            live=Live(Pipeline(a.snapshot))
            try:
                i=0
                while not a.frames or i<a.frames:
                    image=grab()
                    result=dict(width=image.shape[1],height=image.shape[0],people=live.update(image))
                    print(json.dumps(result,ensure_ascii=False),file=output,flush=True)
                    i+=1
            except KeyboardInterrupt:
                pass
            finally:
                live.close()
    elif a.command=="fetch":
        from .assets import fetch
        fetch()
    elif a.command=="predict":
        from .pipeline import Pipeline
        from .data import rgb
        print(json.dumps(Pipeline(a.snapshot).predict(rgb(a.image)),ensure_ascii=False))
    elif a.command=="train":
        from .experiment import train
        train(a.dataset,a.cache,a.snapshot,a.production,augment=a.augment)
    else:
        from .experiment import evaluate
        print(json.dumps(evaluate(a.dataset,a.cache,a.snapshot),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
