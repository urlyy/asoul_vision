"""Export the selected PyTorch epoch and check its logits against ONNX Runtime."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .data import digest
from .model import SIDE, OutfitClassifier


def export(args):
    torch.set_num_threads(4)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (
        digest(args.backbone / "model.safetensors") != ck["backbone_sha256"]
        or digest(args.backbone / "config.json") != ck["config_sha256"]
    ):
        raise ValueError("Use the same official backbone files as training")
    if getattr(args, "visibility", False):
        from .visibility import VisibilityExpert

        model = VisibilityExpert(args.backbone, ck["pairs"]).eval()
    else:
        model = OutfitClassifier(args.backbone, ck["pairs"]).eval()
    state = model.state_dict()
    if ("parts.weight" in ck["state"]) != bool(getattr(args, "visibility", False)):
        raise ValueError("Use --visibility exactly for visibility expert checkpoints")
    state.update(ck["state"])
    model.load_state_dict(state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(19)
    pixels = torch.randint(256, (3, SIDE, SIDE, 3), generator=generator, dtype=torch.uint8)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work, torch.inference_mode():
        path = Path(work) / "model.onnx"
        torch.onnx.export(
            model,
            pixels[:1],
            path,
            input_names=["rgb"],
            output_names=["pair_logits"],
            dynamic_axes={"rgb": {0: "people"}, "pair_logits": {0: "people"}},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        graph = onnx.load(path)
        # Calibration supplies the operating threshold before desktop deployment.
        onnx.helper.set_model_props(graph, {"pairs": json.dumps(ck["pairs"]), "side": str(SIDE)})
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        del graph
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for count in (1, 3):
            expected = model(pixels[:count]).numpy()
            result = runtime.run(None, {"rgb": pixels[:count].numpy()})[0]
            np.testing.assert_allclose(expected, result, atol=0.003, rtol=0.001)
        del runtime
        path.replace(args.output)
    print(f"Exported epoch {ck['epoch']}, {len(ck['pairs'])} pairs; verified batch sizes 1 and 3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visibility", action="store_true", help="Export a visibility expert checkpoint")
    export(parser.parse_args())
