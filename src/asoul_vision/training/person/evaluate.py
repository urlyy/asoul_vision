"""Evaluate one-to-one person matches, contained duplicates, true closeups and virtual half-body cameras."""

import argparse
import json
from collections import Counter
from pathlib import Path

from asoul_vision.detector import PersonDetector
from asoul_vision.tracking import iou

from ..paths import parse_selection
from .samples import Examples, sideways_probes, upper_camera


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def match(boxes, truth):
    matches, used = {}, set()
    edges = sorted(((iou(b, g), i, j) for i, b in enumerate(boxes) for j, g in enumerate(truth)), reverse=True)
    for overlap, i, j in edges:
        if overlap < 0.5:
            break
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def score(counts, predictions, truth):
    boxes = [b for b, _ in predictions]
    ct = Counter(frames=1, truth=len(truth), predicted=len(boxes))
    matched = match(boxes, truth)
    ct["found"] = len(matched)
    owners = set(matched.values())
    for i, b in enumerate(boxes):
        if i not in matched and any(
            iou(b, truth[j]) >= 0.5
            or (
                intersection(b, truth[j]) >= 0.8 * area(b)
                and 0.06 * area(truth[j]) <= area(b) <= 0.85 * area(truth[j])
            )
            for j in owners
        ):
            ct["duplicates"] += 1
    ct["frames_with_duplicates"] = int(ct["duplicates"] > 0)
    ct["duplicates"] += 0
    counts.update(ct)
    return owners


def evaluate(detector, examples, split, stride=1, predictions=None, threshold=0.5, lateral=False):
    if split not in ("val", "test"):
        raise ValueError("Choose val or test for evaluation")
    detector.threshold = threshold
    records = {} if predictions is None else predictions
    for r in examples.full_frames(split)[::stride]:
        im, _ = examples.scene(r)
        pred = detector.boxes(im)
        record = {"full": pred}
        crop = upper_camera(r)
        if crop:
            image, gt = examples.scene(r, crop)
            partial = detector.boxes(image)
            record["half"] = dict(camera=crop, truth=gt.astype(int).tolist(), detections=partial)
        records[r["id"]] = record
    key = "validation_pose_frames" if split == "val" else "test_pose_frames"
    for rid in examples.plan[key]:
        im, _ = examples.scene(examples.rows[rid])
        boxes = detector.boxes(im)
        records.setdefault(rid, {})["reviewed_pose"] = boxes
    if lateral:
        for i, (im, truth) in enumerate(sideways_probes(examples, split)):
            records[f"sideways-{i}"] = {"sideways": detector.boxes(im), "truth": truth.astype(int).tolist()}
    return summarize(examples, records, threshold)


def summarize(examples, records, threshold=0.5):
    natural, half, poses, lateral = Counter(), Counter(), Counter(), Counter()
    overlap, actual = Counter(), Counter()
    closeups = {(p["frame"], p["person"]) for p in examples.plan["test_camera_closeups"]}

    def keep(detections):
        return [result for result in detections if result[1] >= threshold]

    for rid, record in records.items():
        if "sideways" in record:
            score(lateral, keep(record["sideways"]), record["truth"])
            continue
        truth = [person["box"] for person in examples.rows[rid]["people"]]
        if "full" in record:
            matches = score(natural, keep(record["full"]), truth)
            for j, box in enumerate(truth):
                if any(
                    i != j and intersection(box, b) >= 0.15 * min(area(box), area(b))
                    for i, b in enumerate(truth)
                ):
                    overlap.update(truth=1, found=int(j in matches))
                if (rid, j) in closeups:
                    actual.update(truth=1, found=int(j in matches))
        if "half" in record:
            camera = record["half"]
            score(half, keep(camera["detections"]), camera["truth"])
        if "reviewed_pose" in record:
            score(poses, keep(record["reviewed_pose"]), truth)
    result = dict(
        full=dict(natural),
        half_camera=dict(half),
        overlapping_people=dict(overlap),
        reviewed_floor_and_seated=dict(poses),
        reviewed_closeups=dict(actual),
    )
    if lateral:
        result["sideways_camera"] = dict(lateral)
    return result


def selection_score(metrics):
    def f1(group):
        return 2 * group.get("found", 0) / max(1, group.get("predicted", 0) + group.get("truth", 0))

    full, half = metrics["full"], metrics["half_camera"]
    poses, overlap = metrics["reviewed_floor_and_seated"], metrics["overlapping_people"]
    quality = (
        0.64 * f1(full)
        + 0.14 * f1(half)
        + 0.15 * f1(poses)
        + 0.07 * overlap.get("found", 0) / max(1, overlap.get("truth", 0))
        - 0.10 * poses.get("frames_with_duplicates", 0) / max(1, poses.get("frames", 0))
        - full.get("duplicates", 0) / max(1, full.get("truth", 0))
    )
    if "sideways_camera" in metrics:
        lateral = metrics["sideways_camera"]
        quality = (
            0.9 * quality + 0.1 * f1(lateral) - 0.05 * lateral["frames_with_duplicates"] / lateral["frames"]
        )
    return quality


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    args = parse_selection(parser)
    examples = Examples(args.dataset, args.selection)
    detector = PersonDetector(str(args.model.resolve()), size=640)
    predictions = {} if args.predictions else None
    metrics = evaluate(detector, examples, args.split, predictions=predictions, lateral=True)
    write_json(args.output, metrics)
    if args.predictions:
        write_json(args.predictions, predictions)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
