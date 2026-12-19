"""Exercise macOS session selection and graph assignment without an Apple device."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision import coreml, detector
from asoul_vision.adaptive import AdaptiveSession
from asoul_vision.assets import CLASSIFIERS, DETECTORS
from asoul_vision.cascade import ReviewedDetector

CPU = "CPUExecutionProvider"
GPU = coreml.PROVIDER


class CoreMLTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ZV_DESKTOP="1", ZV_DEVICE="gpu", ZV_CPU="0", ZV_REQUIRE_CUDA="0"))
        self.enterContext(patch.object(coreml, "sys", SimpleNamespace(platform="darwin", stderr=Mock())))
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.enterContext(patch.object(detector, "_cuda_available", return_value=False))
        self.ort = Mock()
        for module in (coreml, detector):
            self.enterContext(patch.object(module, "ort", self.ort))
        self.ort.get_available_providers.return_value = [GPU, CPU]
        self.ort.SessionOptions.side_effect = Mock
        self.cpu, self.gpu = Mock(), Mock()
        self.cpu.get_providers.return_value = [CPU]
        self.gpu.get_providers.return_value = [GPU, CPU]
        self.gpu.get_provider_graph_assignment_info.return_value = [
            SimpleNamespace(ep_name=name, get_nodes=lambda: ["node"]) for name in (GPU, CPU)
        ]
        self.load = self.ort.InferenceSession
        self.load.side_effect = lambda path, options, providers, **kw: self.cpu if providers == [CPU] else self.gpu
        self.inputs = {"images": np.zeros((1, 3, 32, 64), np.float32)}

    def test_device_overrides_and_platform_isolation(self):
        self.assertIs(detector.session(DETECTORS[0], use_gpu=False), self.cpu)
        self.assertIs(detector.session("candidate.onnx"), self.cpu)
        with patch.dict(os.environ, ZV_CPU="1"):
            self.assertIs(detector.session(CLASSIFIERS[0]), self.cpu)
        with patch.dict(os.environ, ZV_DEVICE="cpu"):
            self.assertIs(detector.session(DETECTORS[0]), self.cpu)
        with patch.dict(os.environ, ZV_DEVICE="auto"):
            for name in CLASSIFIERS:
                self.assertIsInstance(detector.session(name), coreml.ClassifierSession)
            for name in DETECTORS + CLASSIFIERS:
                self.assertIs(detector.session(name, use_gpu=False), self.cpu)
            with patch.dict(os.environ, ZV_DESKTOP="0"):
                self.assertIs(detector.session(DETECTORS[0]), self.cpu)
        coreml.sys.platform = "win32"
        self.assertIs(detector.session(DETECTORS[0]), self.cpu)
        self.assertIs(detector.session(CLASSIFIERS[0]), self.cpu)

    def test_auto_compiles_once_for_each_padded_normal_and_zoom_shape(self):
        os.environ["ZV_DEVICE"] = "auto"
        stack = ReviewedDetector(detector.PersonDetector())
        self.gpu.run.return_value = [np.empty((1, 5, 0), np.float32)]
        for color in (0, 255):
            image = np.full((9, 16, 3), color, np.uint8)
            stack.primary.boxes(image)
            stack.zoom.boxes(image)
        self.assertEqual(self.gpu.run.call_count, 4)
        self.assertEqual(self.load.call_count, 2)
        for call, (height, width) in zip(self.load.call_args_list, [(384, 640), (544, 960)]):
            options = call.args[1]
            dimensions = dict(c.args for c in options.add_free_dimension_override_by_name.call_args_list)
            self.assertEqual(dimensions, dict(batch=1, height=height, width=width))
            options.add_session_config_entry.assert_any_call("session.record_ep_graph_assignment_info", "1")
            provider, config = call.kwargs["providers"][0]
            self.assertEqual(provider, GPU)
            self.assertEqual((config["MLComputeUnits"], config["ModelFormat"]), ("CPUAndGPU", "MLProgram"))
            self.assertFalse(call.kwargs["enable_fallback"])

    def test_auto_leaves_failover_and_recovery_to_adaptive_session(self):
        os.environ["ZV_DEVICE"] = "auto"
        self.gpu.run.side_effect = RuntimeError("prediction failed")
        name = DETECTORS[1]
        model = AdaptiveSession(name, detector.session(name), Mock())
        for _ in range(2):
            self.assertIs(model.run(None, self.inputs), self.cpu.run.return_value)
        self.assertIs(model.active, self.cpu)
        self.assertEqual(model.gpu.get_providers()[0], GPU)
        model.pool.submit.assert_not_called()
        self.gpu.run.assert_called_once()
        self.assertEqual(self.cpu.run.call_count, 2)
        self.assertEqual(model.get_providers(), [CPU])
        self.assertEqual(self.load.call_count, 2)

    def test_forced_gpu_rejects_unavailable_or_unassigned_provider(self):
        self.ort.get_available_providers.return_value = [CPU]
        with self.assertRaises(coreml.CoreMLError):
            detector.session(DETECTORS[0]).run(None, self.inputs)
        self.load.assert_not_called()
        self.ort.get_available_providers.return_value = [GPU, CPU]
        self.gpu.get_provider_graph_assignment_info.return_value = [
            SimpleNamespace(ep_name=CPU, get_nodes=lambda: ["node"])
        ]
        with self.assertRaises(coreml.CoreMLError) as failure:
            detector.session(CLASSIFIERS[0])
        self.assertIsInstance(failure.exception.__cause__, coreml.CoreMLError)
        self.cpu.run.assert_not_called()

    def test_forced_gpu_never_silently_retries_prediction_on_cpu(self):
        self.gpu.run.side_effect = RuntimeError("prediction failed")
        with self.assertRaises(coreml.CoreMLError):
            detector.session(DETECTORS[0]).run(None, self.inputs)
        with self.assertRaises(coreml.CoreMLError):
            detector.session(CLASSIFIERS[1]).run(None, {"rgb": np.zeros((1, 2, 2, 3), np.uint8)})
        self.assertEqual(self.gpu.run.call_count, 2)
        self.cpu.run.assert_not_called()

    def test_primary_preserves_rejection_output_for_each_crop(self):
        model = detector.session(CLASSIFIERS[0])
        crops = np.arange(3 * 2 * 2 * 3, dtype=np.uint8).reshape(3, 2, 2, 3)
        self.gpu.run.side_effect = lambda _, batch: [batch["rgb"][:, 0, 0, :2], batch["rgb"][:, 1, 1]]
        scores, adjustment = model.run(None, {"rgb": crops})
        np.testing.assert_array_equal(scores, crops[:, 0, 0, :2])
        np.testing.assert_array_equal(adjustment, crops[:, 1, 1])

    def test_classifier_preserves_metadata_and_crop_order_with_static_people_axis(self):
        model = detector.session(CLASSIFIERS[2])
        options = self.load.call_args.args[1]
        options.add_free_dimension_override_by_name.assert_called_once_with("people", 1)
        self.assertEqual(self.load.call_args.kwargs["providers"][0][1]["ModelFormat"], "NeuralNetwork")
        self.assertIs(model.get_modelmeta(), self.gpu.get_modelmeta.return_value)
        crops = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
        self.gpu.run.side_effect = lambda _, inputs: [inputs["rgb"][:, 0, 0]]
        (scores,) = model.run(None, {"rgb": crops})
        np.testing.assert_array_equal(scores, crops[:, 0, 0])
        self.assertEqual([c.args[1]["rgb"].shape[0] for c in self.gpu.run.call_args_list], [1] * 4)
