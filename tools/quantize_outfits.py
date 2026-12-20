"""Build an INT8 candidate from a verified FP32 model set."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.capi._pybind_state import quantize_matmul_8bits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asoul_vision.assets import (  # noqa: E402
    CLASSIFIERS, DETECTORS, REVIEW_POLICY, digest, verify_models, write_json, write_manifest,
)

BLOCK = 32


def quantize_backbone(model):
    """Pack only DINO projection matrices. Leave heads and decision logic in FP32."""
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    uses = Counter(name for node in graph.node for name in node.input)
    if any(op.domain == "com.microsoft" for op in model.opset_import):
        raise ValueError("Expected an unquantized classifier")
    count = 0
    for node in graph.node:
        if node.op_type != "MatMul" or not node.name.startswith("/layer."):
            continue
        weight = weights.get(node.input[1])
        if weight is None:  # Attention between two activations.
            continue
        if weight.data_type != TensorProto.FLOAT or len(weight.dims) != 2 or uses[weight.name] != 1:
            raise ValueError(f"Unexpected projection weight: {weight.name}")
        rows, cols = weight.dims
        if rows % BLOCK:
            raise ValueError(f"Unaligned projection weight: {weight.name}")
        shape = (cols, rows // BLOCK)
        packed = np.zeros((*shape, BLOCK), np.uint8)
        scales = np.zeros(shape, np.float32)
        zeros = np.zeros(shape, np.uint8)
        quantize_matmul_8bits(packed, numpy_helper.to_array(weight), scales, zeros, BLOCK, cols, rows, True)
        weight.CopyFrom(numpy_helper.from_array(packed, weight.name))
        scale_name = weight.name + "_sc"
        graph.initializer.append(numpy_helper.from_array(scales, scale_name))
        node.input.append(scale_name)
        node.domain = "com.microsoft"
        node.op_type = "MatMulNBits"
        # Allow the CPU provider to use its integer kernel for small batches.
        for key, value in dict(K=rows, N=cols, block_size=BLOCK, bits=8, accuracy_level=4).items():
            node.attribute.append(helper.make_attribute(key, value))
        count += 1
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return count


def convert(source, target, expected):
    model = onnx.load(source)
    count = quantize_backbone(model)
    if count != expected:
        raise ValueError(f"{source.name}: expected {expected} projections, got {count}")
    onnx.save(model, target)
    onnx.checker.check_model(str(target))
    print(f"{source.name}: {count} projections, {target.stat().st_size / 2**20:.1f} MiB")


def build(source, output):
    verify_models(source)
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the source model directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "models"
        stage.mkdir()
        for name in DETECTORS:
            shutil.copyfile(source / name, stage / name)
        for name, layers in zip(CLASSIFIERS, (12, 24, 12), strict=True):
            convert(source / name, stage / name, layers * 6)
        policy = json.loads((source / REVIEW_POLICY).read_text("utf8"))
        policy["models"] = {name: digest(stage / name) for name in CLASSIFIERS}
        write_json(stage / REVIEW_POLICY, policy)
        write_manifest(stage)
        verify_models(stage)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Unquantized model directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
