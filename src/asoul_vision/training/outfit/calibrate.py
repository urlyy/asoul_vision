"""Select the outfit acceptance threshold on complete validation frames using the deployment detector."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from asoul_vision.data import rgb, training_records
from asoul_vision.detector import PersonDetector, session
from asoul_vision.pair_rescue import catalog_confidence
from asoul_vision.tracking import iou

from .data import background_box, digest


def detected_labels(boxes, people, classes):
    labels = np.full(len(boxes), -1, dtype=int)
    used_boxes, used_people = set(), set()
    edges = sorted(
        ((iou(b, p["box"]), i, j) for i, b in enumerate(boxes) for j, p in enumerate(people)), reverse=True
    )
    for overlap, i, j in edges:
        if overlap < 0.5:
            break
        if i not in used_boxes and j not in used_people:
            p = people[j]
            labels[i] = classes.get((p["member"], p["outfit_id"]), -1)
            used_boxes.add(i)
            used_people.add(j)
    return labels


def collect(dataset, detector, model):
    meta = model.get_modelmeta().custom_metadata_map
    classes = {tuple(pair): i for i, pair in enumerate(json.loads(meta["pairs"]))}
    side = int(meta["side"])
    truth, negative, scores, batch = [], [], [], []
    frames = people = 0

    def add(image, box, label, is_background):
        x, y, right, bottom = box
        batch.append(cv2.resize(image[y:bottom, x:right], (side, side), interpolation=cv2.INTER_AREA))
        truth.append(label)
        negative.append(is_background)
        if len(batch) == 16:
            scores.append(model.run(None, {"rgb": np.stack(batch)})[0])
            batch.clear()

    for row in training_records(dataset, dataset / "training-partition.json"):
        if row["split"] != "val" or row["kind"] != "frame" or row.get("annotation_scope") == "outfit_cards":
            continue
        frames += 1
        people += len(row["people"])
        image = rgb(dataset / row["image"])
        boxes = [box for box, _ in detector.boxes(image)]
        for box, label in zip(boxes, detected_labels(boxes, row["people"], classes)):
            add(image, box, label, False)
        tile = background_box(row)
        if tile:
            add(image, tile, -1, True)
    if batch:
        scores.append(model.run(None, {"rgb": np.stack(batch)})[0])
    if not scores or not people:
        raise ValueError("No complete annotated validation frames available")
    return np.concatenate(scores), np.asarray(truth), np.asarray(negative), people, frames


def choose_threshold(
    scores,
    labels,
    background,
    total,
    error_rate,
    background_rate=0.02,
    *,
    strangers=None,
    error_denominator=None,
):
    """Rank validation F1 under independent budgets. Confirmed strangers have zero budget."""
    if not 0 <= error_rate < 1 or not 0 <= background_rate <= 1:
        raise ValueError("Invalid error or background budget")
    if not total or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected finite validation logits and positive support")
    error_budget = int(error_rate * (total if error_denominator is None else error_denominator))
    right = scores.argmax(axis=1) == labels
    best = None
    for weight in (0.0, 0.25, 0.5, 1.0, 2.0):
        strength = catalog_confidence(scores, weight)
        order = np.argsort(-strength, kind="stable")
        conf = strength[order]
        background_kept = background[order].cumsum()
        kept = np.arange(1, len(conf) + 1) - background_kept
        good = right[order].cumsum()
        wrong = kept - good
        usable = (wrong <= error_budget) & (background_kept <= int(background_rate * background.sum()))
        if strangers is not None:
            usable &= strangers[order].cumsum() == 0
        usable &= np.r_[np.diff(conf) != 0, True]
        if not usable.any():
            continue
        f1 = 2 * good / (total + kept)
        idx = np.argmax(np.where(usable, f1, -1))
        quality = (float(f1[idx]), int(good[idx]), -int(wrong[idx]), -weight)
        if best is None or quality > best[0]:
            threshold = float(conf[idx])
            if idx + 1 < len(conf):
                mid = (float(conf[idx + 1]) + threshold) / 2
                if float(np.float32(mid)) > float(conf[idx + 1]):
                    threshold = mid
            best = (
                quality,
                dict(
                    gap_weight=weight,
                    threshold=threshold,
                    correct=int(good[idx]),
                    wrong=int(wrong[idx]),
                    background_accepted=int(background_kept[idx]),
                    f1=float(f1[idx]),
                ),
            )
    if best is None:
        raise ValueError("Validation yielded no acceptable positive threshold")
    return best[1]


def calibrate(args):
    import onnx

    if not (args.dataset / "training-partition.json").is_file() or not all(
        0 <= rate < 1 for rate in (args.error_rate, args.background_rate)
    ):
        raise ValueError("Supply the frozen partition and a valid error rate")
    detector = PersonDetector(str(args.detector.resolve()), size=640)
    detector.threshold = 0.5
    model = session(str(args.input.resolve()))
    data = collect(args.dataset, detector, model)
    scores, labels, background, total, frames = data
    result = choose_threshold(scores, labels, background, total, args.error_rate, args.background_rate)
    del model
    graph = onnx.load(args.input)
    meta = {p.key: p.value for p in graph.metadata_props}
    meta.update({k: str(result[k]) for k in ("threshold", "gap_weight")})
    if getattr(args, "defer_below", None) is not None:
        meta["defer_below"] = str(args.defer_below)
        result["defer_below"] = args.defer_below
    onnx.helper.set_model_props(graph, meta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        tmp = Path(work) / "calibrated.onnx"
        onnx.save(graph, tmp)
        tmp.replace(args.output)
    result.update(
        frames=frames,
        annotated_people=total,
        background_tiles=int(background.sum()),
        proposed_boxes=int((~background).sum()),
        validation_error_budget=int(args.error_rate * total),
        background_error_budget=int(args.background_rate * background.sum()),
    )
    for key, path in (
        ("detector", args.detector),
        ("classifier", args.output),
        ("annotations", args.dataset / "annotations.jsonl"),
        ("partition", args.dataset / "training-partition.json"),
    ):
        result[f"{key}_sha256"] = digest(path)
    args.output.with_suffix(".calibration.json").write_text(json.dumps(result, indent=2), "utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--defer-below", type=float, help="Mark this as a reviewer, invoked below this primary confidence"
    )
    parser.add_argument(
        "--error-rate",
        type=float,
        default=0.018,
        help="Maximum wrong labels as a fraction of all annotated validation people",
    )
    parser.add_argument(
        "--background-rate",
        type=float,
        default=0.02,
        help="Maximum fraction of sampled empty tiles that may receive a label",
    )
    calibrate(parser.parse_args())
