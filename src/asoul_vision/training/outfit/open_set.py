"""Fit member, foreign-object and readability heads on the shared DINOv3 encoder."""

import argparse
import base64
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from asoul_vision.assets import CLASSIFIERS, digest, verify_models, write_json, write_manifest
from asoul_vision.data import rgb
from asoul_vision.detector import session
from asoul_vision.open_set import palette, profile_score
from asoul_vision.tracking import iou

from .data import background_box, read_splits

POOLED = "/Concat_output_0"
MASK = "/Sigmoid_output_0"


def regions(graph):
    """Expose pools over two overlapping regions of the original foreground tokens."""
    tensors = {v for node in graph.node for v in node.output}
    if not {POOLED, MASK, "/Mul_output_0"} <= tensors:
        raise ValueError("Expected the primary OutfitClassifier export")
    for name, first, last in [("upper", 0, 5), ("torso", 4, 11)]:
        mask = np.zeros((12, 12), np.float32)
        mask[first:last, 2:-2] = 1
        graph.initializer.append(numpy_helper.from_array(mask.reshape(1, 144, 1), name + "_mask"))
        graph.node.extend([
            helper.make_node("Mul", ["/Mul_output_0", name + "_mask"], [name + "_tokens"]),
            helper.make_node("ReduceMean", [name + "_tokens"], [name], axes=[1], keepdims=0),
        ])


def examples(dataset, row, guests, training):
    image = rgb(dataset / row["image"])
    examples = []

    def crop(box):
        x, y, r, b = box
        return cv2.resize(image[y:b, x:r], (192, 192), interpolation=cv2.INTER_AREA)

    for i, person in enumerate(row["people"]):
        oid, member = person["outfit_id"], person["member"]
        pixels = crop(person["box"])
        examples.append((member, oid, "known", pixels))
        seed = int(row["id"][:6], 16) + i
        if training and seed % 4 == 0:
            # Only the readability fit uses these synthetic negatives.
            side = 10 + seed % 19
            blur = cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA)
            blocked = pixels.copy()
            blocked[48 + seed % 32:] = pixels[-8:].mean((0, 1))
            face = pixels[:45 + seed % 22, 40:152]
            for sample in (cv2.resize(blur, (192, 192)), blocked, cv2.resize(face, (192, 192))):
                examples.append((member, oid, "obscured", sample))
    if training:
        for box in guests.get(row["id"], []):
            examples.append(("", "", "guest", crop(box)))
        if row["kind"] == "frame" and row.get("annotation_scope") != "outfit_cards":
            tile = background_box(row)
            if tile:
                examples.append(("", "", "tile", crop(tile)))
    return examples


def collect(net, dataset, rows, guests, training):
    labels, features, colours, batch = [], [], [], []

    def flush():
        if batch:
            scores, appearance, mask, upper, torso = net.run(None, {"rgb": np.stack(batch)})
            features.append(np.column_stack([scores, appearance, mask, upper, torso]))
            colours.extend(palette(im, fg) for im, fg in zip(batch, mask, strict=True))
            batch.clear()

    def load(row):
        return examples(dataset, row, guests, training)

    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), 128):
            for items in pool.map(load, rows[start:start + 128]):
                for member, oid, kind, pixels in items:
                    labels.append((member, oid, kind))
                    batch.append(pixels)
                    if len(batch) == 24:
                        flush()
    flush()
    return np.asarray(labels), np.vstack(features), np.asarray(colours)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)


def fit(pairs, train, validation):
    labels, vectors, colours = train
    members, ids, kind = labels.T
    names = np.unique(pairs[:, 0])
    known = kind == "known"
    negative = np.isin(kind, ("tile", "guest"))
    weights = np.where(kind == "guest", 100, np.where(negative, 4, 1)).astype("f")
    appearance = vectors[:, len(pairs):]
    blocks = [appearance[:, :1536], appearance[:, 1680:], appearance[:, 1536:1680]]
    center = np.concatenate([block[known].mean(0) for block in blocks])
    scales = [block[known].std(0) for block in blocks]
    scale = np.concatenate([s + np.median(s) * 0.25 for s in scales]).clip(1e-6)
    normalized = (np.column_stack(blocks) - center) / scale
    design = np.column_stack([normalized, np.full(len(kind), 3, "f")])

    def ridge(select, targets):
        x = design[select]
        xt = x.T * weights[select]
        covariance = xt @ x
        covariance.flat[::len(covariance) + 1] += 1500
        return np.linalg.solve(covariance, xt @ targets[select].astype("f"))

    identity = ridge(known | negative, np.column_stack([members[:, None] == names, negative]))
    readable = ridge(known | negative | (kind == "obscured"), known)
    coefficients = np.column_stack([identity, readable])
    classes = [np.flatnonzero(known & (ids == oid)) for oid in pairs[:, 1]]
    if not all(map(len, classes)) or len(names) != 5:
        raise ValueError("Missing training coverage for a catalog outfit or member")
    prototypes = unit(np.stack([normalized[i, :1536].mean(0) for i in classes]))
    gallery = colours[np.concatenate(classes)]
    train_scores = vectors[:, :len(pairs)]
    mean = train_scores[known].mean(0)
    std = train_scores[known].std(0)
    denom = (std + np.median(std) * 0.25).clip(1e-6)
    scores = unit((train_scores - mean) / denom)
    centers = unit(np.stack([scores[i].mean(0) for i in classes]))
    cosines = [scores[i] @ centers[j] for j, i in enumerate(classes)]
    profile = [mean, denom, centers, np.array([a.mean() for a in cosines]),
               np.array([a.std() + 0.04 for a in cosines])]
    truth, val, val_colours = validation
    logits = val[:, :len(pairs)]
    correct = (truth[:, 2] == "known") & (truth[:, 1] == pairs[logits.argmax(1), 1])
    # Cap the low tail relative to typical true positives. A well separated
    # validation set should not force a fixed share of known outfits to be novel.
    tail, median = np.percentile(logits[correct].max(1), [1, 50])
    low = min(tail, 0.39 * median)
    borderline = 0.52 * median
    similarity, patterns = [], []
    for i in np.flatnonzero(correct):
        j = logits[i].argmax()
        ref = colours[classes[j]]
        similarity.append((ref[:, :52] @ val_colours[i, :52]).max())
        tint = (ref[:, 52:] @ val_colours[i, 52:]).max()
        patterns.append(profile_score(logits[i], j, profile, tint))
    config = dict(members=names.tolist(), counts=list(map(len, classes)), low=float(low),
                  profile_min=float(np.percentile(patterns, 0.65)), profile=[a.tolist() for a in profile],
                  borderline=float(borderline), colour_min=min(0.78, float(np.percentile(similarity, 0.25))))
    packed = base64.b64encode((gallery * 255).round().astype("uint8").tobytes()).decode("ascii")
    return config, packed, center, scale, prototypes, coefficients


def attach(model, parameters):
    config, packed, center, scale, prototypes, coefficients = parameters
    graph = model.graph
    regions(graph)
    for name, data in [
        ("member_center", center), ("member_scale", scale),
        ("visual_centers", prototypes.T), ("member_weights", coefficients[:-1]),
        ("member_bias", coefficients[-1] * 3), ("pooled_center", center[:1536]),
        ("pooled_scale", scale[:1536]), ("eps", np.array(1e-6, "f")),
    ]:
        graph.initializer.append(numpy_helper.from_array(data, name))

    def op(kind, inputs, output, **kwargs):
        graph.node.append(helper.make_node(kind, inputs, [output], **kwargs))

    op("Concat", [POOLED, "upper", "torso", MASK], "member_features", axis=1)
    op("Sub", ["member_features", "member_center"], "centered")
    op("Div", ["centered", "member_scale"], "standard")
    op("Gemm", ["standard", "member_weights", "member_bias"], "members")
    op("Sub", [POOLED, "pooled_center"], "centered_pool")
    op("Div", ["centered_pool", "pooled_scale"], "scaled_pool")
    op("ReduceL2", ["scaled_pool"], "length", axes=[1], keepdims=1)
    op("Max", ["length", "eps"], "safe_length")
    op("Div", ["scaled_pool", "safe_length"], "unit_pool")
    op("MatMul", ["unit_pool", "visual_centers"], "similarities")
    op("ReduceMax", ["similarities"], "nearest", axes=[1], keepdims=1)
    op("Concat", ["members", "nearest", MASK], "open_evidence", axis=1)
    graph.output.append(helper.make_tensor_value_info("open_evidence", TensorProto.FLOAT, ["people", 152]))
    graph.output.append(helper.make_tensor_value_info("unit_pool", TensorProto.FLOAT, ["people", 1536]))
    props = {item.key: item.value for item in model.metadata_props}
    helper.set_model_props(model, dict(props, open_set=json.dumps(config), palettes=packed))
    onnx.checker.check_model(model)


def train_heads(args):
    verify_models(args.models)
    if args.output.exists():
        raise FileExistsError(args.output)
    train, val = read_splits(args.dataset, args.dataset / "splits/selection.json")
    guests = json.loads(args.guests.read_text("utf8")) if args.guests else {}
    by_id = {row["id"]: row for row in train}
    if set(guests) - by_id.keys():
        raise ValueError("Use manually verified guest boxes on training images only")
    for ident, boxes in guests.items():
        row = by_id[ident]
        for box in boxes:
            x, y, r, b = box
            if (not all(type(v) is int for v in box)
                    or not (0 <= x < r <= row["width"] and 0 <= y < b <= row["height"])
                    or any(iou(box, p["box"]) >= 0.5 for p in row["people"])):
                raise ValueError(f"Invalid or overlapping guest box on {ident}")
    model = onnx.load(args.models / CLASSIFIERS[0])
    pairs = np.array(json.loads(next(p.value for p in model.metadata_props if p.key == "pairs")))
    if set(map(tuple, pairs)) != {(p["member"], p["outfit_id"]) for row in train for p in row["people"]}:
        raise ValueError("Classifier classes differ from the training selection")
    if len(model.graph.output) != 1:
        raise ValueError("Expected a closed-set base model")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        path = Path(work) / "features.onnx"
        regions(model.graph)
        for name, width in [(POOLED, 1536), (MASK, 144), ("upper", 768), ("torso", 768)]:
            model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, ["people", width]))
        onnx.save(model, path)
        del model
        net = session(str(path.resolve()))
        print("Collecting training features", len(train), flush=True)
        training = collect(net, args.dataset, train, guests, True)
        print("Calibrating on validation frames", len(val), flush=True)
        params = fit(pairs, training, collect(net, args.dataset, val, guests, False))
        model = onnx.load(args.models / CLASSIFIERS[0])
        attach(model, params)
        dest = Path(work) / "models"
        dest.mkdir()
        for name in verify_models(args.models):
            if name not in (CLASSIFIERS[0], "review-policy.json"):
                shutil.copyfile(args.models / name, dest / name)
        primary = dest / CLASSIFIERS[0]
        onnx.save(model, primary)
        ready = session(str(primary.resolve()))
        for n in (1, 4):
            sample = np.random.default_rng(1211).integers(256, size=(n, 192, 192, 3), dtype="uint8")
            logits, evidence, appearance = ready.run(None, {"rgb": sample})
            np.testing.assert_allclose(logits, net.run(None, {"rgb": sample})[0], atol=0.003, rtol=0.001)
            if (evidence.shape != (n, 152) or appearance.shape != (n, 1536)
                    or not np.isfinite(evidence).all() or not np.isfinite(appearance).all()):
                raise ValueError("Invalid exported open-set features")
        del ready, net
        policy = json.loads((args.models / "review-policy.json").read_text("utf8"))
        policy["models"][primary.name] = digest(primary)
        write_json(dest / "review-policy.json", policy)
        write_manifest(dest)
        verify_models(dest)
        dest.rename(args.output)
    print("Fitted member and visibility heads", {k: v for k, v in params[0].items() if k not in ("profile", "counts")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guests", type=Path, help="JSON training image ID to manually reviewed foreign boxes")
    train_heads(parser.parse_args())
