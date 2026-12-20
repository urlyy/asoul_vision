import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from asoul_vision.adaptive import AdaptiveSession, device_summary, enable_adaptive
from asoul_vision.assets import CLASSIFIERS, DETECTORS
from asoul_vision.detector import session


def model(provider):
    net = Mock()
    net.get_providers.return_value = [provider + "ExecutionProvider"]
    return net


class AdaptiveTests(unittest.TestCase):
    def test_cpu_probe_in_cuda_worker(self):
        with patch.dict(os.environ, ZV_REQUIRE_CUDA="1", ZV_CPU="0"), \
                patch("asoul_vision.detector.ort.InferenceSession") as create:
            session(os.path.abspath(__file__), use_gpu=False)
            self.assertEqual(create.call_args.kwargs["providers"], ["CPUExecutionProvider"])

    def setUp(self):
        self.route = AdaptiveSession("test", model("CUDA"), Mock())
        self.route.cpu = model("CPU")

    def test_switch_and_recover_only_after_sustained_advantage(self):
        r = self.route
        for t in (.005, .005, .009, .006, .006):
            r._record(.010, t)
        self.assertIs(r.active, r.gpu)
        r._record(.010, .006)
        self.assertIs(r.active, r.cpu)
        for _ in range(3):
            r._record(.002, .0015)
        self.assertIs(r.active, r.cpu)
        for _ in range(3):
            r._record(.010, .005)
        self.assertIs(r.active, r.gpu)

    def test_one_pending_probe_and_failure_isolation(self):
        r = self.route
        future = Future()
        r.pool.submit.return_value = future
        for _ in range(2):
            self.assertIs(r.run(None, {}), r.gpu.run.return_value)
        future.set_exception(RuntimeError("unavailable"))
        self.assertIs(r.run(None, {}), r.gpu.run.return_value)
        r.pool.submit.assert_called_once()

    def test_active_failure_retries_same_input(self):
        r = self.route
        r.gpu.run.side_effect = RuntimeError("unavailable")
        self.assertIs(r.run(None, {"x": 1}), r.cpu.run.return_value)
        r.cpu.run.assert_called_once_with(None, {"x": 1})
        self.assertIs(r.active, r.cpu)

    def test_routes_are_independent_and_cuda_zoom_is_lazy(self):
        p = Mock()
        p.detector.model, p.detector.check.model, p.joint, p.reviewer.net, p.reviewer.specialist.net = (
            model("CUDA") for _ in range(5)
        )
        p.detector.zoom.model = None
        enable_adaptive(p)
        self.addCleanup(p.probe_pool.shutdown)
        self.assertIsNone(p.detector.zoom.model)
        zoom = p.detector.zoom_wrapper(model("CUDA"))
        self.assertIsInstance(zoom, AdaptiveSession)
        self.assertIsNot(zoom.gpu, p.detector.primary.model.gpu)
        self.assertEqual(device_summary(p), "检测模型(GPU) · 分类模型(GPU)")
        with patch("asoul_vision.adaptive.session", return_value=model("CPU")) as load:
            r = p.detector.model
            r._compare(r.gpu, .01, None, {})
            load.assert_called_once_with(r.name, use_gpu=False)
            for _ in range(3):
                r._record(.01, .003)
        self.assertEqual(device_summary(p), "检测模型(部分CPU/部分GPU) · 分类模型(GPU)")

    def test_cuda_never_preloads_cpu_or_probes_classifiers(self):
        p = Mock()
        with patch("asoul_vision.adaptive.session") as load:
            enable_adaptive(p, cuda=True)
            self.addCleanup(p.probe_pool.shutdown)
            for route in (p.detector.primary.model, p.detector.check.model, p.detector.zoom.model,
                          p.joint, p.reviewer.net, p.reviewer.specialist.net):
                for _ in range(5):
                    self.assertFalse(route._should_probe(.2 if route.name in CLASSIFIERS else .005))
                self.assertIs(route.active, route.gpu)
            load.assert_not_called()

    def test_cuda_only_probes_slow_detectors_with_headroom(self):
        r = AdaptiveSession(DETECTORS[0], model("CUDA"), Mock(), cuda=True)
        with patch("asoul_vision.adaptive.available_commit_mib", return_value=5000) as free:
            self.assertEqual([r._should_probe(.02) for _ in range(3)], [False, False, True])
            free.return_value = 3000
            self.assertFalse(r._should_probe(.02))
            r.cpu = model("CPU")
            pending = r.pending = Future()
            pending.set_running_or_notify_cancel()
            r.trim(pressure=True)
            self.assertIsNotNone(r.cpu)
            pending.set_result((.02, .01))
            r.trim(pressure=True)
            self.assertIsNone(r.cpu)
            self.assertIsNone(r.pending)
            r.active = r.cpu = model("CPU")
            r.trim(pressure=True)
            self.assertIs(r.cpu, r.active)

    def test_idle_cpu_release_is_deferred_to_probe_thread(self):
        r = AdaptiveSession(DETECTORS[0], model("CUDA"), Mock(), cuda=True)
        r.cpu = model("CPU")
        r.last_probe = 10
        with patch("asoul_vision.adaptive.monotonic", return_value=39) as now:
            r.trim(pressure=False)
            self.assertIsNotNone(r.cpu)
            now.return_value = 40
            r.trim(pressure=False)
            self.assertIsNone(r.cpu)
            r.pool.submit.assert_called_once()
            r.pool.submit.call_args.args[0]()

    def test_cuda_failure_only_loads_affected_cpu_model_when_safe(self):
        r = AdaptiveSession(CLASSIFIERS[1], model("CUDA"), Mock(), cuda=True)
        with patch("asoul_vision.adaptive.available_commit_mib", return_value=1024) as free, \
                patch("asoul_vision.adaptive.session", return_value=model("CPU")) as load:
            r.gpu.run.side_effect = RuntimeError("unavailable")
            with self.assertRaises(MemoryError):
                r.run(None, {})
            free.return_value = 5000
            r.gpu.run.side_effect = MemoryError()
            with self.assertRaises(MemoryError):
                r.run(None, {})
            load.assert_not_called()
            r.gpu.run.side_effect = RuntimeError("unavailable")
            r.run(None, {})
            self.assertIs(r.active, load.return_value)
            load.assert_called_once_with(r.name, use_gpu=False)
