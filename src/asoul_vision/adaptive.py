"""Per-model device selection for the desktop worker."""
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .assets import CLASSIFIERS, DETECTORS
from .detector import session


class AdaptiveSession:
    """One caller per model. Only the inactive session runs in the probe pool."""

    def __init__(self, name, gpu, pool):
        self.name = name
        self.gpu = gpu
        self.cpu = None
        self.active = gpu
        self.pool = pool
        self.pending = None
        self.next_probe = 0.0
        self.wins = 0

    def get_providers(self):
        return self.active.get_providers()

    def _cpu(self):
        if self.cpu is None:
            self.cpu = session(self.name, use_gpu=False)
        return self.cpu

    def _compare(self, current, elapsed, outputs, inputs):
        other = self._cpu() if current is self.gpu else self.gpu
        start = monotonic()
        other.run(outputs, inputs)
        return elapsed, monotonic() - start

    def _record(self, elapsed, alternate):
        # Ignore timer noise and isolated stalls, especially after a shape change.
        faster = alternate < elapsed * 0.8 and elapsed - alternate > 0.001
        self.wins = self.wins + 1 if faster else 0
        if self.wins >= 3:
            self.active = self.cpu if self.active is self.gpu else self.gpu
            self.wins = 0
            print(f"{self.name} 切换到 {self.get_providers()[0]}", file=sys.stderr, flush=True)
        self.next_probe = monotonic() + (1 if self.wins else 8)

    def run(self, outputs, inputs):
        if self.pending is not None and self.pending.done():
            try:
                self._record(*self.pending.result())
            except Exception as exc:
                print(f"{self.name} 备用设备试跑失败，保留当前设备：{exc}", file=sys.stderr)
                self.wins = 0
                self.next_probe = monotonic() + 60
            self.pending = None

        start = monotonic()
        try:
            result = self.active.run(outputs, inputs)
        except Exception as exc:
            # Do not race a pending probe when failing over.
            if self.pending is not None:
                self.pending.cancel() or self.pending.exception()
                self.pending = None
            other = self._cpu() if self.active is self.gpu else self.gpu
            result = other.run(outputs, inputs)
            self.active = other
            self.wins = 0
            self.next_probe = monotonic() + 60
            print(f"{self.name} 推理失败，改用 {self.get_providers()[0]}：{exc}", file=sys.stderr)
            return result

        if self.pending is None and start >= self.next_probe:
            # Inputs are newly allocated by the detector and classifier for each call.
            self.pending = self.pool.submit(self._compare, self.active, monotonic() - start, outputs, inputs)
        return result


def enable_adaptive(pipeline):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="device-probe")
    pipeline.probe_pool = pool
    det = pipeline.detector

    def route(model):
        return AdaptiveSession(DETECTORS[0], model, pool)

    shared = det.zoom.model is det.model
    det.model = det.primary.model = route(det.model)
    det.zoom_wrapper = route
    if shared:
        det.zoom.model = det.model
    elif det.zoom.model is not None:
        det.zoom.model = route(det.zoom.model)
    det.check.model = AdaptiveSession(DETECTORS[1], det.check.model, pool)
    pipeline.joint = AdaptiveSession(CLASSIFIERS[0], pipeline.joint, pool)
    review = pipeline.reviewer
    review.net = AdaptiveSession(CLASSIFIERS[1], review.net, pool)
    review.specialist.net = AdaptiveSession(CLASSIFIERS[2], review.specialist.net, pool)


def device_summary(pipeline):
    def label(*models):
        devices = {"CPU" if m.get_providers()[0] == "CPUExecutionProvider" else "GPU" for m in models}
        return "部分CPU/部分GPU" if len(devices) > 1 else devices.pop()

    det, review = pipeline.detector, pipeline.reviewer
    detectors = [det.model, det.check.model]
    if det.zoom.model is not None:
        detectors.append(det.zoom.model)
    return f"检测模型({label(*detectors)}) · 分类模型({label(pipeline.joint, review.net, review.specialist.net)})"
