import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from asoul_vision.adaptive import AdaptiveSession, device_summary, enable_adaptive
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
