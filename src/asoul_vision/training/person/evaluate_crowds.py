"""Compare gated high-resolution and crowd-specific proposals with verified YOLO26n boxes."""

import argparse
import json
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path

from asoul_vision.cascade import distinct
from asoul_vision.detector import PersonDetector
from asoul_vision.tracking import iou

from ..paths import parse_selection
from .evaluate import score, write_json
from .samples import Examples, digest, sideways_probes, upper_camera


def verified(proposals, reference):
    return [
        (box, confidence)
        for box, confidence in proposals
        if confidence >= 0.50
        or (confidence >= 0.20 and any(value >= 0.50 and iou(box, b) >= 0.50 for b, value in reference))
    ]


def recover(boxes, proposals):
    """Preserve first-pass boxes, suppress duplicate torsos and near-coincident boxes."""
    result = list(boxes)
    for box, confidence in proposals:
        if confidence < 0.50 or not all(distinct(box, other) for other, _ in result):
            continue
        result.append((box, confidence))
    return result


def predict(image, primary, secondary, enlarged, specialist):
    boxes = primary.boxes(image)
    check = any(0.20 <= value < 0.50 for _, value in boxes)
    reference = secondary.boxes(image) if check else []
    base = verified(boxes, reference)
    uncertain = [
        (a, b)
        for a, p in boxes
        if 0.20 <= p < 0.50 and (a, p) not in base
        for b, q in reference
        if 0.20 <= q < 0.50 and iou(a, b) >= 0.50
    ]

    def supported(detector):
        if not uncertain:
            return []
        return [
            (box, score)
            for box, score in detector.boxes(image)
            if any(iou(a, box) >= 0.50 and iou(b, box) >= 0.50 for a, b in uncertain)
        ]

    high = supported(enlarged)
    result = {"verified": base, "enlarged": recover(base, high)}
    if specialist:
        extra = supported(specialist)
        result["specialist"] = recover(base, extra)
        result["combined"] = recover(result["enlarged"], extra)
    return result, check, bool(uncertain)


def count_frame(totals, row, predictions):
    truth = [person["box"] for person in row["people"]]
    small = {j for j, b in enumerate(truth) if len(truth) >= 3 and b[3] - b[1] <= row["height"] * 0.5}
    for key, boxes in predictions.items():
        counts = totals[key]
        found = score(counts, boxes, truth)
        counts.update(
            unmatched=len(boxes) - len(found),
            multi_truth=len(truth) if len(truth) >= 2 else 0,
            multi_found=len(found) if len(truth) >= 2 else 0,
            small_group_truth=len(small),
            small_group_found=len(small & found),
        )


def extra_scenes(data, split):
    for row in data.full_frames(split):
        if upper_camera(row):
            for ratio in (0.22, 0.32, None):
                image, boxes = data.scene(row, upper_camera(row, ratio))
                yield "half" if ratio is None else f"closeup_{ratio}", image, boxes.tolist()
    key = "validation_pose_frames" if split == "val" else "test_pose_frames"
    for rid in data.plan[key]:
        image, boxes = data.scene(data.rows[rid])
        yield "reviewed_poses", image, boxes.tolist()
    for image, boxes in sideways_probes(data, split):
        yield "sideways", image, boxes.tolist()


def evaluate(args):
    data = Examples(args.dataset, args.selection)
    primary = PersonDetector(str(args.primary.resolve()), size=640)
    primary.threshold = 0.20
    secondary = PersonDetector(str(args.secondary.resolve()), size=640)
    secondary.threshold = 0.20
    enlarged = copy(primary)
    enlarged.size, enlarged.threshold = 960, 0.50
    specialist = None
    if args.specialist:
        specialist = PersonDetector(str(args.specialist.resolve()), size=640)
        specialist.threshold = 0.50
    totals, checks, revisits = defaultdict(Counter), 0, 0
    records = {}
    for row in data.full_frames(args.split):
        image, _ = data.scene(row)
        predictions, check, revisit = predict(image, primary, secondary, enlarged, specialist)
        count_frame(totals, row, predictions)
        checks += int(check)
        revisits += int(revisit)
        if args.predictions:
            records[row["id"]] = predictions
    if args.predictions:
        write_json(args.predictions, records)
    supplemental = defaultdict(lambda: defaultdict(Counter))
    if args.extra_scenes:
        for kind, image, truth in extra_scenes(data, args.split):
            predictions, _, _ = predict(image, primary, secondary, enlarged, specialist)
            for key, boxes in predictions.items():
                score(supplemental[kind][key], boxes, truth)
    return dict(
        split=args.split,
        selection_sha256=digest(args.selection),
        primary_sha256=digest(args.primary),
        secondary_sha256=digest(args.secondary),
        specialist_sha256=digest(args.specialist) if args.specialist else None,
        secondary_frames=checks,
        revisit_frames=revisits,
        metrics=totals,
        supplemental=supplemental,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--primary", type=Path, default=Path("models/person-yolo26n.onnx"))
    parser.add_argument("--secondary", type=Path, default=Path("models/person-yolo26s.onnx"))
    parser.add_argument("--specialist", type=Path, help="Optional crowd-specific checkpoint exported as ONNX")
    parser.add_argument(
        "--extra-scenes",
        action="store_true",
        help="Also check tight cameras, floor poses and synthetic sideways views",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    args = parse_selection(parser)
    report = evaluate(args)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
