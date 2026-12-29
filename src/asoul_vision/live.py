"""Track detected people, schedule joint classification and service the desktop worker."""

import base64
import ctypes
import errno
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image

from . import coreml
from .adaptive import AdaptiveSession, available_commit_mib, device_summary, enable_adaptive
from .assets import ROOT
from .data import rgb
from .open_set import can_show_unknown
from .pipeline import Pipeline
from .screen_capture import MonitorCapture
from .temporal import UNKNOWN_MAX_GAP, distinct_view
from .tracking import Tracks, fingerprint, iou

MAX_LIVE_CANDIDATES = 12
MAX_LIVE_RESULTS = 10


class Live:
    """One stream, one tracker, at most one classifier task in flight."""

    def __init__(self, pipeline, *, asynchronous=True, temporal=True):
        self.pipeline = pipeline
        self.pool = ThreadPoolExecutor(max_workers=1) if asynchronous and temporal else None
        self.temporal = temporal
        self.future = None
        self.unknown_sources = {}
        self.last_classification = None
        self.tracks = Tracks()
        self.last_scene = None
        self.scene_generation = 0
        self.pending_people = []
        self.waiting_for_memory = False

    def suspend_capture(self):
        free = available_commit_mib()
        if isinstance(self.pipeline.joint, AdaptiveSession) and self.pipeline.joint.cuda:
            # Only detectors can have idle CPU probes. They run on this thread.
            det = self.pipeline.detector
            for model in (det.model, det.check.model, det.zoom.model):
                if isinstance(model, AdaptiveSession):
                    model.trim(pressure=free < 3072)
        # Avoid repeated pauses and resumes near the low-memory threshold.
        suspend = free < (1536 if self.waiting_for_memory else 768)
        if suspend != self.waiting_for_memory:
            self.waiting_for_memory = suspend
            state = "暂停" if suspend else "恢复"
            print(f"系统可用提交额度 {free} MiB，{state}识别", file=sys.stderr, flush=True)
            if suspend:
                self.reset()
        return suspend

    def reset(self):
        self.tracks.clear()
        self.unknown_sources.clear()
        self.last_scene = None
        self.pending_people = []
        self.scene_generation += 1

    def _complete_group(self, image, detections, now):
        """Require a unique match in two consecutive views before adding a person."""
        previous, self.pending_people = self.pending_people, []
        detector = self.pipeline.detector
        if not 2 <= len(detections) < MAX_LIVE_CANDIDATES or not hasattr(type(detector), "additional_people"):
            return detections
        additions = detector.additional_people(image, detections)[: MAX_LIVE_CANDIDATES - len(detections)]
        confirmed = []
        for box, score in additions:
            appearance = fingerprint(image, box)
            self.pending_people.append((box, appearance, now))
            matches = [
                old
                for old, signature, when in previous
                if 0 < now - when <= 8 / 30
                and iou(old, box) >= 0.5
                and np.abs(appearance - signature).mean() <= 0.12
            ]
            if len(matches) == 1 and sum(iou(matches[0], b) >= 0.5 for b, _ in additions) == 1:
                confirmed.append((box, score))
        return detections + confirmed

    def _apply(self, keys, labels, now, *, delayed=False):
        for key, result in zip(keys, labels, strict=True):
            track = self.tracks.recent.get(key)
            if track is None or track.seen_at != now:
                # The target disappeared or has only an unverified box this frame.
                continue
            label = dict(result)
            observed = now
            if label.get("outfit_status") == "unknown":
                observed = self.unknown_sources.get(key) if delayed else now
                if observed is None or not can_show_unknown(track.box) or not 0 <= now - observed <= UNKNOWN_MAX_GAP:
                    track.outfit_history.clear()
                    track.label = {}
                    track.retry = True
                    continue
            ranked = label.pop("_ranked_outfit", None)
            track.label = (
                track.outfit_history.apply(label, ranked, observed) if self.temporal else label
            )
            # Recheck once after a new track emerges from an overlap. Identical
            # outfits at different positions remain legal.
            pending = result.get("outfit_status") == "unknown" and not track.label.get("member")
            track.retry = self.temporal and (pending or (track.retry and track.classified_at == float("-inf")))
            track.classified_at = now

    @staticmethod
    def _observation(image, box, previous):
        if previous is not None:
            old, signature = previous
            # A detector can jitter when only the surroundings are moving.
            # Check the same screen region before counting a recentered crop.
            if old != box and iou(old, box) >= 0.8 and not distinct_view(
                fingerprint(image, old)[1:-1, 1:-1], signature
            ):
                return None
        return box, fingerprint(image, box)[1:-1, 1:-1]

    def _classify(self, keys, boxes, image, previous_views):
        crops = [image[y:b, x:r] for x, y, r, b in boxes]
        previous = self.last_classification
        if (
            previous
            and boxes == previous[0]
            and all(np.array_equal(crop, saved) for crop, saved in zip(crops, previous[1]))
        ):
            labels = previous[2]
        else:
            labels = self.pipeline.classify(image, boxes, include_rank=self.temporal)
            self.last_classification = None
            if sum(crop.nbytes for crop in crops) <= 8 * 1024 * 1024:
                self.last_classification = (boxes, [crop.copy() for crop in crops], labels)
        if self.temporal:
            # Keep the view that produced the classification, not the newer frame
            # on which the asynchronous result happens to arrive.
            labels = [
                dict(label, _unknown_view=self._observation(image, box, previous_view))
                if label.get("outfit_status") == "unknown" else label
                for box, label, previous_view in zip(boxes, labels, previous_views, strict=True)
            ]
        return keys, labels

    def update(self, image, *, timestamp=None):
        # A scene cut only needs a coarse colour map. Avoid averaging all
        # 8 million pixels of a 4K screen on every tracking update.
        sample = cv2.resize(image, (128, 72), interpolation=cv2.INTER_LINEAR)
        scene = cv2.resize(sample, (32, 18), interpolation=cv2.INTER_AREA).astype("int16")
        if self.last_scene is not None and np.abs(scene - self.last_scene).mean() > 38:
            self.reset()
        self.last_scene = scene
        detector = self.pipeline.detector
        now = monotonic() if timestamp is None else timestamp
        if self.temporal and hasattr(type(detector), "boxes_with_weak"):
            detections, weak = detector.boxes_with_weak(image)
            detections = self._complete_group(image, detections, now)
        else:
            detections, weak = detector.boxes(image), []
        boxes = [box for box, _ in detections[:MAX_LIVE_CANDIDATES]]
        weak_boxes = [box for box, _ in weak[: MAX_LIVE_CANDIDATES - len(boxes)]]
        current = self.tracks.update(image, boxes, timestamp=now, weak_boxes=weak_boxes)
        # A cached or in-flight unknown must not survive loss of a usable view.
        for key, track in self.tracks.recent.items():
            if key not in current or current[key].weak or not can_show_unknown(track.box):
                self.unknown_sources.pop(key, None)
            elif not track.outfit_history.expired(now):
                continue
            if track.outfit_history.pending_member or track.label.get("outfit_status") == "unknown":
                track.outfit_history.clear()
                track.label = {}
                track.retry = True
        if self.future and self.future.done():
            finished, self.future = self.future, None
            self._apply(*finished.result(), now, delayed=True)
            self.unknown_sources.clear()
        if self.future is None:
            ready = [
                k
                for k, t in current.items()
                if not t.weak and (not self.temporal or now - t.classified_at > (0.15 if t.retry else 0.45))
            ]
            keys = sorted(ready, key=lambda k: current[k].classified_at)[:MAX_LIVE_RESULTS]
            if not self.temporal:
                for track in current.values():
                    track.label = {}
            if keys:
                batch = [current[k].box for k in keys]
                views = [current[k].outfit_history.last_view for k in keys]
                if self.pool is None:
                    self._apply(*self._classify(keys, batch, image, views), now)
                else:
                    self.unknown_sources = {k: now for k in keys if can_show_unknown(current[k].box)}
                    self.future = self.pool.submit(self._classify, keys, batch, image, views)
        return [
            dict(t.label, box=list(map(int, t.box)), track_id=k)
            for k, t in current.items()
            if t.label.get("outfit_id") or (
                t.label.get("outfit_status") == "unknown" and t.label.get("member") and not t.weak
            )
        ][:MAX_LIVE_RESULTS]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)


def _worker_reply(output, payload, desktop):
    """A desktop window can close while the worker is finishing the current frame."""
    try:
        output.write(json.dumps(payload, ensure_ascii=True) + "\n")
        output.flush()
    except OSError as exc:
        # Windows can return EINVAL for a write to a pipe whose reader just exited.
        if desktop and (isinstance(exc, BrokenPipeError) or (os.name == "nt" and exc.errno == errno.EINVAL)):
            return False
        raise
    return True


def _preview(image):
    h, w = image.shape[:2]
    preview = cv2.resize(image, (960, max(1, round(960 * h / w))), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise ValueError("无法编码预览")
    return base64.b64encode(jpg).decode("ascii")


def worker(output):
    if os.name == "nt":
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    live = None
    mac = coreml.mode()
    last = None
    phase = "采集屏幕"
    desktop = os.environ.get("ZV_DESKTOP") == "1"
    monitor = MonitorCapture()
    try:
        for command in sys.stdin:
            try:
                action, _, target = command.strip().partition(" ")
                if action == "pause":
                    monitor.close()
                    if live:
                        live.reset()
                    result = {"paused": True}
                elif action == "screenshot":
                    if last is None:
                        raise ValueError("还没有画面")
                    folder = Path.home() / "Pictures" / "asoul_vision"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".png")
                    Image.fromarray(last).save(path)
                    result = {"path": str(path)}
                else:
                    if live is None:
                        phase = "加载识别模型"
                        if desktop and available_commit_mib() < 2048:
                            raise MemoryError("加载模型前系统可用提交额度不足 2 GiB")
                        if not _worker_reply(output, {"status": "models"}, desktop):
                            return
                        if mac in ("auto", "gpu") and not _worker_reply(output, {"status": "coreml"}, desktop):
                            return
                        live = Live(load_worker_pipeline())
                        device = (
                            "CPU"
                            if live.pipeline.joint.get_providers()[0] == "CPUExecutionProvider"
                            else "GPU"
                        )
                        device_name = inference_device_name(device)
                        if mac == "auto" and device == "CPU":
                            if not _worker_reply(output, {"status": "cpu_fallback"}, desktop):
                                return
                    phase = "采集屏幕"
                    bounds = None
                    if action == "overlay" and target:
                        bounds = tuple(map(int, target.split()))
                        if len(bounds) != 4 or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                            raise ValueError("显示器位置无效")
                    if desktop and bounds and live.suspend_capture():
                        if last is not None:
                            last = None
                            monitor.close()
                        paused = dict(
                            people=[], width=bounds[2] - bounds[0], height=bounds[3] - bounds[1],
                            scene_generation=live.scene_generation, device="系统内存不足，等待恢复",
                        )
                        sleep(0.25)
                        if not _worker_reply(output, paused, desktop):
                            return
                        continue
                    if desktop and last is None:
                        if not _worker_reply(output, {"status": "capture"}, desktop):
                            return
                    last = monitor.grab(bounds) if bounds else monitor.grab()
                    phase = "运行识别"
                    people = live.update(last)
                    h, w = last.shape[:2]
                    result = dict(
                        people=people,
                        width=w,
                        height=h,
                        scene_generation=live.scene_generation,
                        device=device_summary(live.pipeline) if isinstance(live.pipeline.joint, AdaptiveSession) else device,
                        device_name=device_name,
                    )
                    if action != "overlay":
                        result["image"] = _preview(last)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                if desktop and isinstance(exc, MemoryError):
                    result = {"error": f"{phase}失败。系统内存不足，请关闭其他占用较大的程序后重新开启识别。"}
                elif (
                    not desktop
                    or action in ("pause", "screenshot")
                    or isinstance(exc, coreml.CoreMLError)
                    or (phase == "采集屏幕" and isinstance(exc, PermissionError))
                ):
                    result = {"error": str(exc)}
                else:
                    hint = {
                        "加载识别模型": (
                            "可先切换到 CPU 试用。若仍失败，检查安装包是否完整。"
                            if os.environ.get("ZV_REQUIRE_CUDA") == "1"
                            else "请确认 App 安装完整。"
                        ),
                        "采集屏幕": "请解锁桌面，确认显示器仍连接后重试。",
                        "运行识别": "请重新开启识别。若仍失败，请查看日志。",
                    }[phase]
                    result = {"error": f"{phase}失败。{hint}"}
            if not _worker_reply(output, result, desktop):
                return
    finally:
        monitor.close()
        if live:
            live.close()
            if isinstance(live.pipeline.joint, AdaptiveSession):
                live.pipeline.probe_pool.shutdown(wait=True, cancel_futures=True)


def load_worker_pipeline():
    mac = coreml.mode() in ("auto", "gpu")
    if not mac and os.environ.get("ZV_WORKER_CUDA_PROBE") != "1":
        return Pipeline()
    try:
        pipeline = Pipeline()
        probe = ROOT / "probe.webp"
        if not probe.is_file():
            probe = ROOT / "desktop/probe.webp"
        image = rgb(probe)
        pipeline.predict(image)
        cuda = not mac and pipeline.detector.model.get_providers()[0] == "CUDAExecutionProvider"
        if cuda:
            # First use of the separate 960 session can block tracking for
            # over a second. Initialise both fallback paths before capture.
            pipeline.detector.warmup_fallbacks(image)
        if os.environ.get("ZV_DEVICE", "auto") == "auto":
            enable_adaptive(pipeline, cuda=cuda)
        return pipeline
    except MemoryError:
        raise
    except Exception:
        if os.environ.get("ZV_DEVICE") == "gpu":
            raise
        if not mac and available_commit_mib() < 4096:
            raise MemoryError("系统剩余提交额度不足以加载 CPU 备用模型")
        traceback.print_exc(file=sys.stderr)
        backend = "Core ML" if mac else "CUDA"
        print(f"{backend} 模型试跑失败，改用 CPU。", file=sys.stderr)
        pipeline = None
        os.environ.update(ZV_CPU="1", ZV_REQUIRE_CUDA="0")
    return Pipeline()


def inference_device_name(device):
    if os.name != "nt":
        return None
    try:
        if device == "GPU":
            driver = ctypes.WinDLL("nvcuda.dll")
            adapter = ctypes.c_int()
            name = ctypes.create_string_buffer(256)
            if (
                driver.cuDeviceGet(ctypes.byref(adapter), 0) == 0
                and driver.cuDeviceGetName(name, len(name), adapter) == 0
            ):
                return name.value.decode("utf-8", errors="replace")
        else:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        pass
    return None
