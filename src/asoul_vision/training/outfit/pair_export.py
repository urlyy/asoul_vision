"""Export the validation-selected pair candidate for evaluation. First output is revised logits.

python -m asoul_vision.training.outfit.pair_export --backbone DIR --checkpoint readout/best.pt --run RUN --large L.onnx --output RUN/pair.onnx
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from . import SIDE
from .data import digest
from .pair_features import encode, load_encoder
from .pair_train import TOP, Compare


class Reviewed(nn.Module):
    def __init__(self, encoder, comparator, factor):
        super().__init__()
        self.encoder = encoder
        self.comparator = comparator
        self.factor = factor

    def forward(self, rgb):
        patches, foreground, logits = encode(self.encoder, rgb)
        ids = torch.topk(logits, TOP, dim=1).indices
        delta = self.comparator(patches, foreground, ids)[0]
        update = torch.zeros_like(logits).scatter(1, ids, delta)
        return logits + self.factor * update, logits


def export(args):
    torch.set_num_threads(3)
    report = json.loads((args.run / "report.json").read_text("utf8"))
    cal = report["calibration"]
    if digest(args.large) != report["inputs"]["large"] or digest(args.checkpoint) != report["checkpoint"]:
        raise ValueError("The L graph or its readout changed since proposal collection")
    branch = args.branch or report["winner"]
    if not branch or branch == "baseline":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
            path = Path(work) / "baseline.onnx"
            shutil.copyfile(args.large, path)
            path.replace(args.output)
        print("Used unmodified calibrated L")
        return
    if not report["branches"][branch]["selected"]:
        raise ValueError("No comparator improved the validation baseline")
    ck = torch.load(args.run / f"{branch}.pt", weights_only=True, map_location="cpu")
    if ck["checkpoint"] != digest(args.checkpoint) or ck["selection"] != report["selection"]:
        raise ValueError("Comparator and backbone run differ")
    chosen = report["branches"][branch]["selected"]
    if any(ck[key] != chosen[key] for key in ("epoch", "factor")) or ck["checkpoint"] != report["checkpoint"]:
        raise ValueError("Comparator selection differs from the validation report")
    model, pairs = load_encoder(args.backbone, args.checkpoint)
    if pairs != ck["pairs"]:
        raise ValueError("Comparator candidate order changed")
    head = Compare(len(pairs))
    head.load_state_dict(ck["state"])
    model = Reviewed(model, head, ck["factor"]).eval()
    generator = torch.Generator().manual_seed(1212)
    pixels = torch.randint(256, (3, SIDE, SIDE, 3), generator=generator, dtype=torch.uint8)
    names = ["rgb", "reviewed_logits", "pair_logits"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work, torch.inference_mode():
        path = Path(work) / "model.onnx"
        expected = {n: [s.numpy() for s in model(pixels[:n])] for n in (1, 3)}
        torch.onnx.export(
            model,
            pixels[:1],
            path,
            input_names=names[:1],
            output_names=names[1:],
            dynamic_axes={k: {0: "people"} for k in names},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        del model
        graph = onnx.load(path)
        onnx.helper.set_model_props(
            graph,
            {
                "pairs": json.dumps(pairs),
                "side": str(SIDE),
                **{key: str(cal[key]) for key in ("threshold", "gap_weight", "defer_below")},
                "review_branch": json.dumps(branch),
                "review_factor": str(ck["factor"]),
            },
        )
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        del graph
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for count, reference in expected.items():
            result = runtime.run(None, {"rgb": pixels[:count].numpy()})
            for predicted, target in zip(result, reference, strict=True):
                np.testing.assert_allclose(predicted, target, atol=0.004, rtol=0.001)
        del runtime
        path.replace(args.output)
    print(f"Verified {branch} on batches of 1 and 3. Output {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--branch",
        choices=("pair", "contrast", "baseline"),
        help="Export a specific validation-qualified ablation",
    )
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args())
