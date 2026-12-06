"""Frozen ONNX encoders. Training queries and screen captures use the same crops."""
import cv2
import numpy as np
import onnxruntime as ort
from .detector import session

CCIP_MEAN = np.array([.48145466, .4578275, .40821073], np.float32)
CCIP_STD = np.array([.26862954, .26130258, .27577711], np.float32)
DINO_MEAN = np.array([.485, .456, .406], np.float32)
DINO_STD = np.array([.229, .224, .225], np.float32)


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def encode_pixels(img, size, mean, std):
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    values = (resized.astype(np.float32) / 255 - mean) / std
    return np.ascontiguousarray(values.transpose(2, 0, 1))


def prepare(person):
    return (encode_pixels(person, 384, CCIP_MEAN, CCIP_STD),
            encode_pixels(person, 224, DINO_MEAN, DINO_STD))


class Encoders:
    def __init__(self):
        # DirectML's fused CCIP operators can reset the device on Windows.
        # Keep classification on its background CPU thread in that distribution.
        gpu = "CUDAExecutionProvider" in ort.get_available_providers()
        self.identity = session("ccip-caformer24-feature.onnx", use_gpu=gpu)
        self.garment = session("dinov2-small.onnx", use_gpu=gpu)

    @staticmethod
    def run(model, batch):
        input_ = model.get_inputs()[0]
        if isinstance(input_.shape[0], int) and input_.shape[0] == 1 and len(batch) > 1:
            return np.concatenate([model.run(None, {input_.name: row[None]})[0] for row in batch])
        return model.run(None, {input_.name: batch})[0]

    def batch(self, prepared):
        heads, bodies = zip(*prepared)
        return self.identify(heads), self.describe(bodies)

    def identify(self, prepared):
        return normalized(self.run(self.identity, np.stack(prepared)))

    def describe(self, prepared):
        return normalized(self.run(self.garment, np.stack(prepared))[:, 0])
