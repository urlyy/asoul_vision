"""Evaluate the default Pipeline.predict results against complete frames in the frozen partition."""

from collections import Counter

from asoul_vision.data import rgb

from .person.evaluate import match
from .person.samples import upper_camera


def evaluate(pipe, rows, dataset):
    return score(pipe, ((rgb(dataset / row["image"]), row["people"]) for row in rows))


def score_cards(pipe, rows, dataset):
    """Score only reviewed boxes. Unlabelled people are neither targets nor negatives."""
    counts = Counter()
    for row in rows:
        truth = row["people"]
        predictions = pipe.classify(rgb(dataset / row["image"]), [p["box"] for p in truth])
        counts.update(frames=1, annotated=len(truth))
        for p, t in zip(predictions, truth, strict=True):
            if p.get("outfit_status") == "unknown" and p.get("member"):
                counts["unknown_outfit"] += 1
            elif not p["outfit_id"]:
                counts["rejected"] += 1
            elif (p["member"], p["outfit_id"]) == (t["member"], t["outfit_id"]):
                counts["pair_correct"] += 1
            else:
                counts["pair_wrong"] += 1
    return dict(counts)


def camera_views(data, split, ratio):
    for row in data.full_frames(split):
        bounds = upper_camera(row, ratio)
        if bounds and row["people"][0].get("mask_kind") == "silhouette":
            image, boxes = data.scene(row, bounds)
            yield image, [dict(row["people"][0], box=boxes[0].tolist())]


def score(pipe, views):
    counts = Counter()
    for image, truth in views:
        result = pipe.predict(image, include_rejected=True)
        matched = match([p["box"] for p in result], [p["box"] for p in truth])
        counts.update(
            frames=1,
            annotated=len(truth),
            detected=len(result),
            matched=len(matched),
            missed=len(truth) - len(matched),
        )
        for i, p in enumerate(result):
            t = truth[matched[i]] if i in matched else None
            if p["member"]:
                counts["identity_correct" if t and p["member"] == t["member"] else "identity_wrong"] += 1
            if p["member"] and p["outfit_id"]:
                correct = t and (p["member"], p["outfit_id"]) == (t["member"], t["outfit_id"])
                counts["pair_correct" if correct else "pair_wrong"] += 1
                if t is None:
                    counts["shown_unmatched"] += 1
                elif not correct:
                    counts["wrong_matched"] += 1
            elif p["member"]:
                counts["unknown_outfit"] += 1
                if t is None:
                    counts["shown_unmatched"] += 1
            elif t is not None:
                counts["rejected"] += 1
    return dict(counts)
