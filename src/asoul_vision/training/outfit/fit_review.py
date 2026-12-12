"""Fit the primary novelty score and validation-only consensus policy.

The negative manifests are optional lists of {"split": "train", "image": "..."}
with paths relative to the working directory. Other splits are never used here.
Run python -m asoul_vision.training.outfit.fit_review --help for arguments.
"""

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from asoul_vision.assets import write_manifest
from asoul_vision.cascade import (
    REVIEW_MODEL,
    VISIBILITY_MODEL,
    ReviewedDetector,
    crops,
    familiarity_features,
    unfamiliar,
)
from asoul_vision.data import rgb
from asoul_vision.detector import PersonDetector, session
from asoul_vision.pair_rescue import catalog_confidence
from asoul_vision.training.person.evaluate import match
from asoul_vision.training.person.samples import Examples, upper_camera

from ..paths import parse_selection
from .calibrate import choose_threshold
from .data import background_box, digest, read_splits


def balanced_ridge(scores, negative):
    """Class-balanced least squares. Standardization is folded into inference coefficients."""
    features = familiarity_features(scores).astype(np.float64)
    center, scale = features.mean(0), features.std(0) + 1e-5
    x = (features - center) / scale
    y = np.asarray(negative, dtype=np.float64)
    if not 0 < y.sum() < len(y):
        raise ValueError("Need both known people and negatives")
    weights = 0.5 * len(x) * np.where(y, 1 / y.sum(), 1 / (len(y) - y.sum()))
    average = np.average(x, axis=0, weights=weights)
    x -= average
    coef = np.linalg.solve((x.T * weights) @ x + np.eye(x.shape[1]) * 100, x.T @ (weights * (2 * y - 1)))
    return dict(coef=(coef / scale).tolist(), intercept=-float((center / scale + average) @ coef))


def external_images(manifests):
    for path in manifests:
        for item in json.loads(path.read_text("utf8")):
            if item.get("split") == "train":
                yield Path(item["image"])


def train_negatives(data, rows, negatives, primary, side):
    samples, labels, features = [], [], []
    rng = np.random.default_rng(1212)

    def flush():
        if samples:
            features.extend(primary.run(None, {"rgb": np.stack(samples)})[0])
            samples.clear()

    def add(image, box, negative):
        samples.append(crops(image, [box], side)[0])
        labels.append(negative)
        if len(samples) == 16:
            flush()

    for i, row in enumerate(rows):
        full = row["kind"] == "frame" and row.get("annotation_scope") != "outfit_cards"
        tile = background_box(row) if full else None
        if not tile and i % 3 and row["kind"] == "frame":
            continue
        image = rgb(data.root / row["image"])
        if tile:
            add(image, tile, True)
        for p in row["people"]:
            add(image, p["box"], False)
        if row["kind"] == "frame" and upper_camera(row):
            im, box = data.scene(row, upper_camera(row, rng.uniform(0.2, 0.7)))
            add(im, box[0].astype(int), False)
    for path in negatives:
        image = rgb(path)
        add(image, (0, 0, image.shape[1], image.shape[0]), True)
    flush()
    return np.stack(features), np.asarray(labels)


def validation(data, rows, models, side, pairs, detector, negatives):
    """Score the final detector combination and post-comparison logits on validation only."""
    classes = {tuple(p): i for i, p in enumerate(pairs)}
    labels, groups, batch = [], [], []
    outputs = [[] for _ in models]

    def flush():
        if batch:
            pixels = np.stack(batch)
            for values, net in zip(outputs, models, strict=True):
                values.append(net.run(None, {"rgb": pixels})[0])
            batch.clear()

    def add(image, box, label, group):
        labels.append(label)
        groups.append(group)
        batch.append(crops(image, [box], side)[0])
        if len(batch) == 8:
            flush()

    def view(image, people, group):
        boxes = [b for b, _ in detector.boxes(image)]
        matched = match(boxes, [p["box"] for p in people])
        for i, box in enumerate(boxes):
            p = people[matched[i]] if i in matched else None
            add(image, box, classes[p["member"], p["outfit_id"]] if p else -1, group)

    for row in rows:
        if row["split"] != "val":
            raise ValueError("Only validation scenes may calibrate the review policy")
        image = rgb(data.root / row["image"])
        view(image, row["people"], "full")
        tile = background_box(row)
        if tile:
            add(image, tile, -1, "tile")
        if upper_camera(row) and row["people"][0].get("mask_kind") == "silhouette":
            for ratio, group in ((0.22, "upper22"), (0.32, "upper32"), (None, "half")):
                im, boxes = data.scene(row, upper_camera(row, ratio))
                view(im, [dict(row["people"][0], box=boxes[0].tolist())], group)

    for path in negatives:
        image = rgb(path)
        add(image, (0, 0, image.shape[1], image.shape[0]), -1, "unknown")
        view(image, [], "stranger")
    flush()
    if not labels:
        raise ValueError("No review calibration proposals")
    return [np.concatenate(values) for values in outputs], np.asarray(labels), np.asarray(groups)


def guarded_threshold(logits, labels, groups, error_rate=0.012, background_rate=0.02):
    """Match the post-ranking validation budget, including camera views and empty tiles."""
    unknown = np.isin(groups, ("unknown", "stranger"))
    background = groups == "tile"
    validation = np.isin(groups, ("full", "upper22", "upper32", "half"))
    if not (validation | background | unknown).all() or (labels[~validation] >= 0).any():
        raise ValueError("Invalid validation or negative examples")
    return choose_threshold(
        logits,
        labels,
        background,
        int((validation & (labels >= 0)).sum()),
        error_rate,
        background_rate,
        strangers=unknown,
        error_denominator=int(validation.sum()),
    )


def choose_policy(scores, truth, full, meta, novelty):
    base, large, expert = scores
    primary = catalog_confidence(base, float(meta[0]["gap_weight"]))
    secondary = catalog_confidence(large, float(meta[1]["gap_weight"]))
    partial = catalog_confidence(expert, float(meta[2]["gap_weight"]))
    review = (primary < float(meta[1]["defer_below"])) | unfamiliar(base, **novelty)
    rejected = review & (secondary < float(meta[1]["threshold"]))
    top = large.argmax(1)
    # Frequency is measured only on the original frames, not their synthetic views.
    confusion = Counter(
        (int(a), int(b)) for a, b in zip(top[review & full], truth[review & full]) if b >= 0 and a != b
    )
    frequent = sorted(pair for pair, n in confusion.items() if n >= 3)
    support = rejected & (top == expert.argmax(1))
    minimum = float(meta[2]["threshold"])
    wrong = partial[support & (top != truth) & (partial >= minimum)]
    if len(wrong):
        lower = float(wrong.max())
        better = partial[support & (top == truth) & (partial > lower)]
        minimum = (lower + float(better.min())) / 2 if len(better) else lower + 0.01
    return dict(confusions=frequent, minimum=minimum)


def calibrated_copy(source, destination, values):
    import onnx

    graph = onnx.load(source)
    props = {p.key: p.value for p in graph.metadata_props}
    props.update({k: str(values[k]) for k in ("gap_weight", "threshold")})
    onnx.helper.set_model_props(graph, props)
    onnx.save(graph, destination)


def fit(args):
    data = Examples(args.dataset, args.selection)
    train, val = read_splits(args.dataset, args.selection)
    files = [args.models / name for name in ("member-outfit-dinov3.onnx", REVIEW_MODEL, VISIBILITY_MODEL)]
    detectors = [args.detector, args.confirm]
    if [p.name for p in detectors] != ["person-yolo26n.onnx", "person-yolo26s.onnx"]:
        raise ValueError("The detector filenames must match the runtime files")
    if args.output.exists():
        raise FileExistsError(f"Choose a new candidate models directory: {args.output}")
    detector = ReviewedDetector(*(PersonDetector(str(p.resolve()), size=640) for p in detectors))
    nets = [session(str(path.resolve())) for path in files]
    meta = [dict(net.get_modelmeta().custom_metadata_map) for net in nets]
    pairs = json.loads(meta[0]["pairs"])
    side = int(meta[0]["side"])
    if any(json.loads(m["pairs"]) != pairs or int(m["side"]) != side for m in meta):
        raise ValueError("Mismatched classifiers")
    negatives = list(external_images(args.external))
    if args.external and not negatives:
        raise ValueError("Supplied negative manifests have no training entries")
    negative_ids = [digest(path) for path in negatives]
    if set(negative_ids).intersection(data.rows):
        raise ValueError("External negatives must not overlap reviewed catalog images")
    scores, negative = train_negatives(data, train, negatives, nets[0], side)
    novelty = balanced_ridge(scores, negative)
    logits, truth, groups = validation(data, val, nets, side, pairs, detector, negatives)
    del nets, detector
    results = {}
    for index in (1, 2):
        values = guarded_threshold(logits[index], truth, groups, args.error_rate, args.background_rate)
        results[files[index].name] = values
        meta[index].update(values)
    report = dict(
        pairs=pairs,
        **novelty,
        known=int((~negative).sum()),
        negative=int(negative.sum()),
        selection=digest(args.selection),
        **choose_policy(logits, truth, groups == "full", meta, novelty),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        dest = Path(work) / "models"
        dest.mkdir()
        for p in (*detectors, files[0]):
            shutil.copyfile(p, dest / p.name)
        for p in files[1:]:
            calibrated_copy(p, dest / p.name, results[p.name])
        report["models"] = {p.name: digest(dest / p.name) for p in files}
        (dest / "review-policy.json").write_text(json.dumps(report, indent=2), "utf8")
        write_manifest(dest)
        dest.rename(args.output)
    audit = dict(
        proposals=dict(Counter(groups.tolist())),
        calibration=results,
        selection=report["selection"],
        external=[digest(path) for path in args.external],
        external_images=negative_ids,
        detectors={p.name: digest(p) for p in detectors},
        inputs={p.name: digest(p) for p in files},
        outputs=report["models"],
    )
    (args.output.parent / f"{args.output.name}.review.json").write_text(json.dumps(audit, indent=2), "utf8")
    print({k: v for k, v in report.items() if k not in ("coef", "pairs")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--models", type=Path, required=True, help="Calibrated B, reviewed L and visibility graphs"
    )
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--confirm", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--external", nargs="*", type=Path, default=[])
    parser.add_argument("--error-rate", type=float, default=0.012)
    parser.add_argument("--background-rate", type=float, default=0.02)
    parser.add_argument("--output", required=True, type=Path, help="New candidate models directory")
    fit(parse_selection(parser))
