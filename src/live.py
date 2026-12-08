import base64
import ctypes
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
from PIL import Image, ImageGrab
from .assets import ROOT
from .data import rgb
from .pipeline import Pipeline
from .screen_capture import MonitorCapture
from .tracking import Tracks


class Live:
    def __init__(self, pipeline, *, asynchronous=True, temporal=True):
        self.pipeline=pipeline
        self.pool=ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.temporal=temporal
        self.future=None
        self.tracks=Tracks()
        self.last_scene=None

    def reset(self):
        self.tracks.clear()
        self.last_scene=None

    def _apply(self, keys, labels, now):
        for key, result in zip(keys, labels):
            track = self.tracks.recent.get(key)
            if track is None:
                continue
            label = dict(result)
            ranked = label.pop("_ranked_outfit", None)
            track.label = track.outfit_history.apply(label, ranked, now) if self.temporal else label
            track.classified_at = now

    def _classify(self, keys, boxes, image):
        return keys, self.pipeline.classify(image, boxes, include_rank=self.temporal)

    def update(self, image, *, timestamp=None):
        scene=cv2.resize(image,(32,18),interpolation=cv2.INTER_AREA).astype("int16")
        if self.last_scene is not None and np.abs(scene-self.last_scene).mean()>38:
            self.reset()
        self.last_scene=scene
        boxes=[box for box,_ in self.pipeline.detector.boxes(image)][:12]
        now=monotonic() if timestamp is None else timestamp
        current = self.tracks.update(image, boxes, timestamp=now)
        if self.future and self.future.done():
            finished,self.future=self.future,None
            self._apply(*finished.result(), now)
        if self.future is None:
            ready=[k for k,t in current.items() if now-t.classified_at>.45]
            keys=sorted(ready,key=lambda k:current[k].classified_at)[:5]
            if keys:
                batch=[current[k].box for k in keys]
                if self.pool is None:
                    self._apply(*self._classify(keys, batch, image), now)
                else:
                    self.future=self.pool.submit(self._classify,keys,batch,image)
        return [dict(t.label,box=list(map(int,t.box)),track_id=k)
                for k,t in current.items() if t.label.get("member") or t.label.get("outfit_id")][:5]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)


@lru_cache(maxsize=1)
def capture_device():
    if os.name=="nt":
        try:
            import dxcam
            return dxcam.create(output_color="RGB")
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    return None


def grab():
    device=capture_device()
    if device is not None:
        try:
            image=device.grab(new_frame_only=False)
            if image is not None:
                return image
        except (OSError, RuntimeError):
            capture_device.cache_clear()
    return np.asarray(ImageGrab.grab().convert("RGB"))


def worker(output, snapshot=None):
    if os.name=="nt":
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    live=None
    last=None
    phase="采集屏幕"
    desktop=os.environ.get("ZV_DESKTOP") == "1"
    monitor=MonitorCapture()
    try:
        for command in sys.stdin:
            try:
                action, _, target=command.strip().partition(" ")
                if action=="pause":
                    if live: live.reset()
                    result={"paused":True}
                elif action=="screenshot":
                    if last is None: raise ValueError("还没有画面")
                    folder=Path.home()/"Pictures"/"asoul_vision"
                    folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".png")
                    Image.fromarray(last).save(path)
                    result={"path":str(path)}
                else:
                    if live is None:
                        phase="加载识别模型"
                        print(json.dumps({"status": "models"}), file=output, flush=True)
                        live = Live(load_worker_pipeline(snapshot))
                        device = "GPU" if os.environ.get("ZV_REQUIRE_CUDA") == "1" else "CPU"
                        device_name = inference_device_name(device)
                    phase="采集屏幕"
                    if desktop and last is None:
                        print(json.dumps({"status": "capture"}), file=output, flush=True)
                    if action == "overlay" and target:
                        bounds = tuple(map(int, target.split()))
                        if len(bounds) != 4 or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                            raise ValueError("显示器位置无效")
                        last=monitor.grab(bounds)
                    else:
                        last=grab()
                    phase="运行识别"
                    people=live.update(last)
                    h,w=last.shape[:2]
                    result=dict(people=people,width=w,height=h,
                                device=device, device_name=device_name)
                    if action != "overlay":
                        preview=cv2.resize(last,(960,max(1,round(960*h/w))),interpolation=cv2.INTER_AREA)
                        ok,jpg=cv2.imencode(".jpg",cv2.cvtColor(preview,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,78])
                        if not ok: raise ValueError("无法编码预览")
                        result["image"]=base64.b64encode(jpg).decode("ascii")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                if not desktop or action in ("pause", "screenshot"):
                    result={"error":str(exc)}
                else:
                    hint = {
                        "加载识别模型": ("可先切换到 CPU 试用。若仍失败，检查安装包是否完整。"
                                       if os.environ.get("ZV_REQUIRE_CUDA") == "1" else
                                       "请确认 App 安装完整。"),
                        "采集屏幕": "请解锁桌面，确认显示器仍连接后重试。",
                        "运行识别": "请重新开启识别。若仍失败，请查看日志。",
                    }[phase]
                    result={"error":f"{phase}失败。{hint}"}
            print(json.dumps(result,ensure_ascii=True),file=output,flush=True)
    finally:
        monitor.close()
        if live: live.close()


def load_worker_pipeline(snapshot):
    if os.environ.get("ZV_WORKER_CUDA_PROBE") != "1":
        return Pipeline(snapshot)
    try:
        pipeline = Pipeline(snapshot)
        pipeline.predict(rgb(ROOT / "probe.webp"))
        return pipeline
    except Exception:
        if os.environ.get("ZV_DEVICE") == "gpu":
            raise
        traceback.print_exc(file=sys.stderr)
        print("CUDA 模型试跑失败，改用 CPU。", file=sys.stderr)
        os.environ.update(ZV_CPU="1", ZV_REQUIRE_CUDA="0")
    return Pipeline(snapshot)


def inference_device_name(device):
    if os.name != "nt":
        return None
    try:
        if device == "GPU":
            driver = ctypes.WinDLL("nvcuda.dll")
            adapter = ctypes.c_int()
            name = ctypes.create_string_buffer(256)
            if driver.cuDeviceGet(ctypes.byref(adapter), 0) == 0 and driver.cuDeviceGetName(name, len(name), adapter) == 0:
                return name.value.decode("utf-8", errors="replace")
        else:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        pass
    return None
