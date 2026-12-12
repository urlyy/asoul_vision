"""Freeze evaluation proposals and B/L logits before training any comparison head.

Both graphs must already have their calibrated operating points.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from asoul_vision.data import rgb, training_records
from asoul_vision.detector import PersonDetector, session
from asoul_vision.pair_rescue import catalog_confidence
from asoul_vision.tracking import iou

from ..paths import parse_selection
from . import SIDE
from .calibrate import detected_labels
from .data import background_box, digest, read_splits


def raw_output(net):
    """Use the original scores, including when the deployed L graph also emits revised scores."""
    names = [item.name for item in net.get_outputs()]
    if "pair_logits" in names:
        return "pair_logits"
    if len(names) == 1 and names[0] != "reviewed_logits":
        return names[0]
    raise ValueError("Expected an unmodified classification output named pair_logits")


def operating_points(primary, secondary):
    cal = dict(
        base_gap=float(primary["gap_weight"]),
        base_threshold=float(primary["threshold"]),
        gap_weight=float(secondary["gap_weight"]),
        threshold=float(secondary["threshold"]),
        defer_below=float(secondary["defer_below"]),
    )
    if not np.isfinite(list(cal.values())).all() or min(cal["base_gap"], cal["gap_weight"]) < 0:
        raise ValueError("Invalid calibrated thresholds")
    return cal


def deferred(scores, cal):
    return catalog_confidence(scores, cal["base_gap"]) < cal["defer_below"]


def save_proposals(output, split, pairs, records, base_logits, large_logits, y, bg, total, selection, cal):
    if split not in ("val", "test", "external"):
        raise ValueError("Only evaluation splits can provide proposal scores")
    review = deferred(base_logits, cal)
    if (
        base_logits.shape != (len(records), len(pairs))
        or large_logits.shape != base_logits.shape
        or len(records) != len(y)
        or len(records) != len(bg)
    ):
        raise ValueError("Mismatched proposal lengths")
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / f"{split}-boxes.npz",
        pairs=np.array(pairs),
        split=split,
        selection=selection,
        path=np.array([str(path) for path, _ in records]),
        box=np.array([box if box is not None else (-1,) * 4 for _, box in records]),
        b=base_logits,
        l=large_logits,
        review=review,
        y=np.asarray(y),
        bg=np.asarray(bg, bool),
        total=total,
    )


def run(args):
    cv2.setNumThreads(1)
    train, _ = read_splits(args.dataset, args.selection)
    selection = digest(args.selection)
    args.output.mkdir(parents=True, exist_ok=True)
    recipe = args.output / "proposals.json"
    recipe.unlink(missing_ok=True)
    inputs = {k: digest(getattr(args, k)) for k in ("base", "large", "checkpoint", "detector", "confirm")}
    if args.external:
        inputs["external"] = digest(args.external)
    n = PersonDetector(str(args.detector.resolve()), size=640)
    s = PersonDetector(str(args.confirm.resolve()), size=640)
    n.threshold, s.threshold = 0.2, 0.5
    base, reviewer = (session(str(p.resolve())) for p in (args.base, args.large))
    pairs = json.loads(base.get_modelmeta().custom_metadata_map["pairs"])
    classes = {tuple(pair): i for i, pair in enumerate(pairs)}
    if set(classes) != {(p["member"], p["outfit_id"]) for row in train for p in row["people"]}:
        raise ValueError("Model classes do not match the selected training data")
    for net in (base, reviewer):
        meta = net.get_modelmeta().custom_metadata_map
        if int(meta["side"]) != SIDE or json.loads(meta["pairs"]) != pairs:
            raise ValueError("Expected matching B/L classes and crop sizes")
    base_output, review_output = raw_output(base), raw_output(reviewer)
    cal = operating_points(
        base.get_modelmeta().custom_metadata_map, reviewer.get_modelmeta().custom_metadata_map
    )
    print("Review calibration", cal, flush=True)
    boxes_hash = {}
    rows = list(training_records(args.dataset))
    for split in ("val", "test", "external"):
        if split == "test" and not args.include_test:
            continue
        if split == "external" and not args.external:
            continue
        entries, y, bg, small, large = [], [], [], [], []
        total = 0
        if split == "external":
            scenes = ((Path(path), None) for path in json.loads(args.external.read_text("utf8")))
        else:
            scenes = (
                (args.dataset / row["image"], row)
                for row in rows
                if row["split"] == split
                and row["kind"] == "frame"
                and row.get("annotation_scope") != "outfit_cards"
            )
        for path, row in scenes:
            image = rgb(path)
            if row is None:
                boxes = [(0, 0, image.shape[1], image.shape[0])]
                y.append(-1)
                bg.append(False)
            else:
                total += len(row["people"])
                primary = n.boxes(image)
                refs = s.boxes(image) if any(p < 0.5 for _, p in primary) else []
                boxes = [box for box, p in primary if p >= 0.5 or any(iou(box, q) >= 0.5 for q, _ in refs)]
                y.extend(detected_labels(boxes, row["people"], classes))
                bg.extend([False] * len(boxes))
                tile = background_box(row)
                if tile:
                    boxes.append(tile)
                    y.append(-1)
                    bg.append(True)
            for offset in range(0, len(boxes), 4):
                batch = boxes[offset : offset + 4]
                entries.extend((path, box) for box in batch)
                pixels = np.stack(
                    [
                        cv2.resize(image[t:d, x:r], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
                        for x, t, r, d in batch
                    ]
                )
                scores = base.run([base_output], {"rgb": pixels})[0]
                review = deferred(scores, cal)
                second = np.zeros_like(scores)
                if review.any():
                    second[review] = reviewer.run([review_output], {"rgb": pixels[review]})[0]
                small.extend(scores)
                large.extend(second)
        if not entries:
            raise ValueError(f"No evaluation inputs found for {split}")
        save_proposals(
            args.output, split, pairs, entries, np.stack(small), np.stack(large), y, bg, total, selection, cal
        )
        boxes_hash[split] = digest(args.output / f"{split}-boxes.npz")
        print(split, len(entries), "proposals, deferred", int(deferred(np.stack(small), cal).sum()), flush=True)
    recipe.write_text(
        json.dumps(dict(inputs=inputs, selection=selection, calibration=cal, boxes=boxes_hash), indent=2),
        "utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--detector", type=Path, default=Path("models/person-yolo26n.onnx"))
    parser.add_argument("--confirm", type=Path, default=Path("models/person-yolo26s.onnx"))
    parser.add_argument("--base", type=Path, default=Path("models/member-outfit-dinov3.onnx"))
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Readout checkpoint for the L graph")
    parser.add_argument(
        "--include-test", action="store_true", help="Also freeze scores for optional diagnostics"
    )
    parser.add_argument(
        "--external", type=Path, help="Optional JSON array of external image paths to score as crops"
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parse_selection(parser))
