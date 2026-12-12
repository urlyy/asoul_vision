"""Export a trained YOLO26 detector with the desktop raw xywh + score interface."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_detector(checkpoint, output, branch="one2one"):
    model = YOLO(str(checkpoint)).model.float().cpu().eval()
    head = model.model[-1]
    if model.names != {0: "person"} or getattr(head, "one2one_cv2", None) is None:
        raise ValueError("Expected a one-class, dual-head YOLO26 person checkpoint")
    head.end2end = False
    head.xyxy = False
    head.dynamic = True
    generator = torch.Generator().manual_seed(407)
    inputs = [
        torch.rand((1, 3, 384, 640), generator=generator),
        torch.rand((2, 3, 640, 384), generator=generator),
    ]
    with torch.inference_mode():
        references = []
        for image in inputs:
            _, raw = model(image)
            references.append(head._inference(raw[branch]).numpy())
    if branch == "one2one":
        head.cv2, head.cv3 = head.one2one_cv2, head.one2one_cv3
    head.one2one_cv2 = head.one2one_cv3 = None
    head.export, head.format = True, "onnx"
    model.fuse(verbose=False)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    with tempfile.TemporaryDirectory(dir=output.parent) as workspace:
        candidate = Path(workspace) / "person.onnx"
        torch.onnx.export(
            model,
            inputs[0],
            candidate,
            input_names=["images"],
            output_names=["output0"],
            dynamic_axes={
                "images": {0: "batch", 2: "height", 3: "width"},
                "output0": {0: "batch", 2: "anchors"},
            },
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
        checks = []
        for image, reference in zip(inputs, references):
            scores = session.run(None, {"images": image.numpy()})[0]
            if scores.shape != reference.shape or scores.shape[1] != 5:
                raise ValueError(f"Unexpected detector output {scores.shape}, reference {reference.shape}")
            error = np.abs(scores - reference)
            pixels, probability = float(error[:, :4].max()), float(error[:, 4].max())
            if not (pixels < 0.1 and probability < 0.0005):
                raise ValueError(f"ONNX verification failed (box error {pixels}, score error {probability})")
            checks.append(
                dict(
                    input=list(image.shape),
                    output=list(scores.shape),
                    max_box_error=pixels,
                    max_score_error=probability,
                )
            )
        del session
        candidate.replace(output)
    return dict(
        branch=branch,
        checkpoint_sha256=file_hash(checkpoint),
        onnx_sha256=file_hash(output),
        verification=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--branch", choices=["one2one", "one2many"], default="one2one")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(export_detector(args.checkpoint, args.output, args.branch), indent=2))
