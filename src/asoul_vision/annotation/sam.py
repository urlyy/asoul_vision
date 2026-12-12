"""Box-prompted SAM 2.1 segmentation, using the main runtime provider selection."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ..assets import MODEL_DIR
from ..detector import rgb, session
from .dataset import Box


@dataclass
class Encoding:
    size: tuple[int, int]
    features: dict


class PromptSegmenter:
    """SAM 2.1 Hiera Tiny in image mode. Coordinates refer to the input image."""

    def __init__(self):
        directory = MODEL_DIR / "sam"
        if not all((directory / f"{name}.onnx").is_file() for name in ("encoder", "decoder")):
            raise FileNotFoundError("缺少 SAM 2.1 模型，请先运行 asoul models download --sam。")
        self.encoder = session(directory / "encoder.onnx")
        self.decoder = session(directory / "decoder.onnx")

    def encode(self, image: Image.Image) -> Encoding:
        im = rgb(image.resize((1024, 1024), Image.Resampling.BILINEAR))
        data = np.asarray(im).astype(np.float32) / 255.
        data -= np.array([.485, .456, .406], dtype=np.float32)
        data /= np.array([.229, .224, .225], dtype=np.float32)
        data = np.ascontiguousarray(data.transpose(2, 0, 1)[None])
        out = self.encoder.run(None, {"image": data})
        return Encoding(image.size, dict(zip((v.name for v in self.encoder.get_outputs()), out)))

    def mask(self, encoded: Encoding, box: Box) -> Image.Image:
        width, height = encoded.size
        coords = np.asarray([box[:2], box[2:]], dtype=np.float32)
        coords *= np.array([1024 / width, 1024 / height], dtype=np.float32)
        feeds = dict(encoded.features, point_coords=coords[None], point_labels=np.array([[2, 3]], dtype=np.int64))
        logits = self.decoder.run(["mask_logits"], feeds)[0]
        full = cv2.resize(logits[0, 0], encoded.size, interpolation=cv2.INTER_LINEAR)
        return Image.fromarray((full > 0).astype(np.uint8) * 255)
