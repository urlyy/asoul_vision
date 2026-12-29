"""ONNX Runtime sessions and YOLO26 person detection."""

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from . import coreml
from .assets import CLASSIFIERS, DETECTORS, MODEL_DIR

Box = tuple[int, int, int, int]


def rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    base = Image.new("RGB", rgba.size, (218, 218, 218))
    base.paste(rgba, mask=rgba.getchannel("A"))
    return base


@lru_cache(maxsize=1)
def _cuda_dll_directories():
    # cuDNN loads engine DLLs lazily. Keep the search handles alive for the worker.
    nvidia = Path(ort.__file__).resolve().parent.parent / "nvidia"
    bins = [str(path) for path in sorted(nvidia.glob("*/bin")) if path.is_dir()]
    if bins:
        os.environ["PATH"] = os.pathsep.join([*bins, os.environ.get("PATH", "")])
    return tuple(os.add_dll_directory(path) for path in bins)


@lru_cache(maxsize=1)
def _cuda_available():
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    if os.name == "nt":
        _cuda_dll_directories()
    ort.preload_dlls(directory="" if getattr(sys, "frozen", False) else None)
    return True


def session(name, *, use_gpu=True):
    """Load a named runtime model or an absolute candidate path during training."""
    path = MODEL_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型文件：{path}")
    if use_gpu and coreml.mode() in ("auto", "gpu"):
        if name in DETECTORS:
            return coreml.DetectorSession(path)
        if name in CLASSIFIERS:
            return coreml.ClassifierSession(path)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    force_cpu = os.environ.get("ZV_CPU") == "1"
    require_cuda = use_gpu and not force_cpu and os.environ.get("ZV_REQUIRE_CUDA") == "1"
    cuda = use_gpu and not force_cpu and _cuda_available()
    if require_cuda and not cuda:
        raise RuntimeError(f"{name} 无法使用 CUDA。请检查 NVIDIA 显卡和驱动。")
    if cuda:
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
        )
    elif use_gpu and not force_cpu and "DmlExecutionProvider" in ort.get_available_providers():
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers.insert(0, "DmlExecutionProvider")
    model = ort.InferenceSession(str(path), options, providers=providers)
    if require_cuda:
        if model.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"{name} 的 CUDA 初始化失败。请检查 NVIDIA 驱动和推理日志。")
        model.disable_fallback()
        print(f"[CUDA] {name}", file=sys.stderr, flush=True)
    if len(providers) > 1 and model.get_providers()[0] == "CPUExecutionProvider":
        logging.getLogger(__name__).warning("%s GPU 初始化失败，使用 CPU。", name)
    return model


class PersonDetector:
    def __init__(self, model_name=DETECTORS[0], size=640):
        self.threshold = 0.50
        self.model = session(model_name)
        self.model_name = model_name
        self.size = size
        self._last_detection = None

    def boxes(self, image: Image.Image | np.ndarray, *, proposal_floor=None) -> list[tuple[Box, float]]:
        pixels = image if isinstance(image, np.ndarray) else np.asarray(rgb(image))
        h, w = pixels.shape[:2]
        scale = self.size / max(w, h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        pixels = cv2.resize(pixels, (sw, sh), interpolation=cv2.INTER_LINEAR)
        threshold = self.threshold if proposal_floor is None else proposal_floor
        geometry = (h, w, threshold)
        previous = self._last_detection
        if previous and previous[0] == geometry and np.array_equal(previous[1], pixels):
            return list(previous[2])
        resized = pixels
        pixels = cv2.copyMakeBorder(
            pixels, 0, -sh % 32, 0, -sw % 32, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)
        batch /= 255.0
        try:
            output = self.model.run(None, {"images": batch})
        except UnicodeDecodeError:
            if self.model.get_providers()[0] != "DmlExecutionProvider":
                raise
            logging.getLogger(__name__).warning("DirectML 检测失败，切换到 CPU。", exc_info=True)
            self.model = session(self.model_name, use_gpu=False)
            output = self.model.run(None, {"images": batch})
        pred = output[0][0].T
        pred = pred[pred[:, 4] >= threshold]
        if not len(pred):
            self._last_detection = (geometry, resized, ())
            return []
        boxes = pred[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        scores = pred[:, 4].tolist()
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores, threshold - 1e-5, 0.50)
        result = []
        for idx in sorted(np.asarray(keep).ravel(), key=lambda i: -scores[i]):
            x, y, width, height = boxes[idx]
            bounds = (
                max(0, round(x * w / sw)),
                max(0, round(y * h / sh)),
                min(w, round((x + width) * w / sw)),
                min(h, round((y + height) * h / sh)),
            )
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                result.append((bounds, scores[idx]))
        self._last_detection = (geometry, resized, tuple(result))
        return result
