"""Apple GPU inference for the five production ONNX graphs."""

import os
import sys
from functools import lru_cache

import numpy as np
import onnxruntime as ort

PROVIDER = "CoreMLExecutionProvider"


class CoreMLError(RuntimeError):
    """Surface a forced GPU failure without misreporting a CPU result."""


def mode():
    if sys.platform == "darwin" and os.environ.get("ZV_CPU") != "1":
        device = os.environ.get("ZV_DEVICE", "cpu")
        # Only the desktop worker runs the per-model probes.
        if device == "gpu" or (device == "auto" and os.environ.get("ZV_DESKTOP") == "1"):
            return device
    return "cpu"


def _load(path, model_format, **dimensions):
    if PROVIDER not in ort.get_available_providers():
        raise CoreMLError("当前 ONNX Runtime 不支持 Core ML，请切换到 CPU。")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    for name, value in dimensions.items():
        options.add_free_dimension_override_by_name(name, value)
    config = {"ModelFormat": model_format, "MLComputeUnits": "CPUAndGPU"}
    # CPU kernels are allowed for individual unsupported ops. Whole-session
    # fallback is handled explicitly so the UI can show the actual device.
    model = ort.InferenceSession(
        str(path), options, providers=[(PROVIDER, config), "CPUExecutionProvider"], enable_fallback=False
    )
    groups = model.get_provider_graph_assignment_info()
    nodes = sum(len(group.get_nodes()) for group in groups if group.ep_name == PROVIDER)
    if not nodes or model.get_providers()[0] != PROVIDER:
        raise CoreMLError(f"Core ML 未接管 {path.name}，请切换到 CPU。")
    print(f"[Core ML] {path.name} · {model_format} · {dimensions} · {nodes} nodes", file=sys.stderr, flush=True)
    return model


class DetectorSession:
    """Compile for the actual padded image, retaining both normal and zoom sizes."""

    def __init__(self, path):
        self.path = path

        # Cache per detector, never across model replacements or worker restarts.
        @lru_cache(maxsize=2)
        def load(height, width):
            return _load(path, "MLProgram", batch=1, height=height, width=width)

        self.load = load

    def get_providers(self):
        return [PROVIDER, "CPUExecutionProvider"]

    def run(self, outputs, inputs):
        try:
            height, width = inputs["images"].shape[-2:]
            return self.load(height, width).run(outputs, inputs)
        except Exception as exc:
            raise CoreMLError(f"Core ML 检测失败（{self.path.name}），请切换到 CPU。") from exc


class ClassifierSession:
    """Core ML requires a bounded people axis. Preserve batch order and metadata."""

    def __init__(self, path):
        self.path = path
        try:
            # MLProgram compilation of these ViT weights takes minutes per
            # graph. The NeuralNetwork format avoids that startup penalty.
            self.model = _load(path, "NeuralNetwork", people=1)
        except Exception as exc:
            raise CoreMLError(f"Core ML 加载失败（{path.name}），请切换到 CPU。") from exc

    def get_modelmeta(self):
        return self.model.get_modelmeta()

    def get_providers(self):
        return self.model.get_providers()

    def run(self, outputs, inputs):
        try:
            batches = [self.model.run(outputs, {"rgb": crop[None]}) for crop in inputs["rgb"]]
            return [np.concatenate(scores) for scores in zip(*batches, strict=True)]
        except Exception as exc:
            raise CoreMLError(f"Core ML 分类失败（{self.path.name}），请切换到 CPU。") from exc
