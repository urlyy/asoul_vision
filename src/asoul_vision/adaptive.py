"""Per-model device selection for the desktop worker."""
import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .assets import CLASSIFIERS, DETECTORS
from .detector import session


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("total_ram", ctypes.c_uint64), ("free_ram", ctypes.c_uint64),
        ("total_commit", ctypes.c_uint64), ("free_commit", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64), ("free_virtual", ctypes.c_uint64),
        ("extended", ctypes.c_uint64),
    ]


def available_commit_mib():
    """Windows can refuse allocations even with free physical memory."""
    if sys.platform == "win32":
        status = _MemoryStatus(ctypes.sizeof(_MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.free_commit // (1024 * 1024)
    return float("inf")


class AdaptiveSession:
    """One caller per model. Only the inactive session runs in the probe pool."""

    def __init__(self, name, gpu, pool, *, cuda=False):
        self.name = name
        self.cuda = cuda
        self.slow_runs = 0
        self.gpu = gpu
        self.cpu = None
        self.active = gpu
        self.pool = pool
        self.pending = None
        self.next_probe = 0.0
        self.last_probe = 0.0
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

    def trim(self, *, pressure):
        if self.pending is None and (self.cpu is None or self.cpu is self.active):
            return
        if not pressure and monotonic() - self.last_probe < 30:
            return
        # A running comparison may still be constructing or using the CPU session.
        if self.pending is not None and not (self.pending.cancel() or self.pending.done()):
            return
        self.pending = None
        if self.active is self.gpu and self.cpu is not None:
            # Drop the last reference (and destroy the ORT session) off the capture thread.
            retired = [self.cpu]
            self.cpu = None
            self.pool.submit(retired.clear)
        self.slow_runs = self.wins = 0
        self.next_probe = monotonic() + 30

    def _should_probe(self, elapsed):
        if not self.cuda:
            return True
        # The three large classifiers run asynchronously. Keep a CPU copy
        # only on actual CUDA failure. Probe small detectors only if they
        # repeatedly consume more than half a 30 Hz frame budget.
        if self.name in CLASSIFIERS:
            return False
        if self.active is self.gpu:
            self.slow_runs = self.slow_runs + 1 if elapsed > 1 / 60 else 0
            if self.slow_runs < 3:
                return False
        return available_commit_mib() >= 4096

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
        except MemoryError:
            raise
        except Exception as exc:
            # Do not race a pending probe when failing over.
            if self.pending is not None:
                self.pending.cancel() or self.pending.exception()
                self.pending = None
            if self.cuda and self.active is self.gpu and self.cpu is None and available_commit_mib() < 4096:
                raise MemoryError("系统剩余提交额度不足以加载 CPU 备用模型") from exc
            other = self._cpu() if self.active is self.gpu else self.gpu
            result = other.run(outputs, inputs)
            self.active = other
            self.wins = 0
            self.next_probe = monotonic() + 60
            print(f"{self.name} 推理失败，改用 {self.get_providers()[0]}：{exc}", file=sys.stderr)
            return result

        elapsed = monotonic() - start
        if self.pending is None and start >= self.next_probe and self._should_probe(elapsed):
            # Inputs are newly allocated by the detector and classifier for each call.
            self.last_probe = start
            self.pending = self.pool.submit(self._compare, self.active, elapsed, outputs, inputs)
        return result


def enable_adaptive(pipeline, *, cuda=False):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="device-probe")
    pipeline.probe_pool = pool
    det = pipeline.detector

    def route(model, name=DETECTORS[0]):
        return AdaptiveSession(name, model, pool, cuda=cuda)

    shared = det.zoom.model is det.model
    det.model = det.primary.model = route(det.model)
    det.zoom_wrapper = route
    if shared:
        det.zoom.model = det.model
    elif det.zoom.model is not None:
        det.zoom.model = route(det.zoom.model)
    det.check.model = route(det.check.model, DETECTORS[1])
    pipeline.joint = route(pipeline.joint, CLASSIFIERS[0])
    review = pipeline.reviewer
    review.net = route(review.net, CLASSIFIERS[1])
    review.specialist.net = route(review.specialist.net, CLASSIFIERS[2])


def device_summary(pipeline):
    def label(*models):
        devices = {"CPU" if m.get_providers()[0] == "CPUExecutionProvider" else "GPU" for m in models}
        return "部分CPU/部分GPU" if len(devices) > 1 else devices.pop()

    det, review = pipeline.detector, pipeline.reviewer
    detectors = [det.model, det.check.model]
    if det.zoom.model is not None:
        detectors.append(det.zoom.model)
    return f"检测模型({label(*detectors)}) · 分类模型({label(pipeline.joint, review.net, review.specialist.net)})"
