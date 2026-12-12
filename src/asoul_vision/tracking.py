"""Short track continuity without carrying a label across an appearance change."""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .temporal import OutfitHistory


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, bottom = min(a[2], b[2]), min(a[3], b[3])
    common = max(r - x, 0) * max(bottom - y, 0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return common / max(1, area - common)


def fingerprint(image, box):
    x, y, right, bottom = box
    crop = image[y:bottom:3, x:right:3]
    return cv2.resize(crop, (8, 12), interpolation=cv2.INTER_AREA).astype("f4") / 255.0


def _shared_appearance(a, signature_a, b, signature_b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])

    def sample(box, signature):
        width = box[2] - box[0]
        height = box[3] - box[1]
        sx, sy = (right - left) / width, (bottom - top) / height
        transform = np.float32(
            [
                [sx, 0, 8 * (left - box[0]) / width + (sx - 1) / 2],
                [0, sy, 12 * (top - box[1]) / height + (sy - 1) / 2],
            ]
        )
        return cv2.warpAffine(
            signature,
            transform,
            (8, 12),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return np.abs(sample(a, signature_a) - sample(b, signature_b)).mean()


def _translation(previous, box, near, far, expected):
    # A change in extent at one edge is not movement of the whole person.
    near_shift = box[near] - previous[near]
    far_shift = box[far] - previous[far]
    span = max(box[far] - box[near], previous[far] - previous[near])
    if abs(near_shift - far_shift) >= 0.15 * span and abs(far_shift - expected) < abs(near_shift - expected):
        return far_shift
    return near_shift


def _covers_smaller(a, b, fraction=0.5):
    """Reject a second detection of the same person, even a contained partial box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width > 0 and height > 0 and width * height >= fraction * area


@dataclass
class Track:
    box: tuple
    appearance: np.ndarray
    seen_at: float
    velocity: tuple = (0.0, 0.0)
    label: dict = field(default_factory=dict)
    classified_at: float = float("-inf")
    outfit_history: OutfitHistory = field(default_factory=OutfitHistory)
    last_signature: np.ndarray | None = None
    weak: bool = False
    retry: bool = False


class Tracks:
    def __init__(self):
        self.frame = 0
        self.serial = 0
        self.recent = {}

    def clear(self):
        self.recent.clear()

    def update(self, image, boxes, *, timestamp=None, weak_boxes=()):
        self.frame += 1
        now = self.frame / 30 if timestamp is None else timestamp
        current = {}
        signatures = [fingerprint(image, box) for box in boxes]
        recent = {
            key: track for key, track in self.recent.items() if 0 <= now - track.seen_at <= 8 / 30 + 1e-6
        }
        edges = []
        predictions = {}
        recrops = []
        neighbors_per_box = [0] * len(boxes)
        for key, track in recent.items():
            elapsed = now - track.seen_at
            dx, dy = (speed * elapsed for speed in track.velocity)
            predicted = tuple(edge + shift for edge, shift in zip(track.box, (dx, dy, dx, dy)))
            predictions[key] = predicted
            neighbors = 0
            alternate = None
            for index, box in enumerate(boxes):
                overlap = iou(predicted, box)
                if overlap <= 0.30:
                    continue
                neighbors += 1
                neighbors_per_box[index] += 1
                difference = np.abs(track.appearance - signatures[index]).mean()
                if overlap > 0.40 and difference <= 0.16:
                    # Prefer the better appearance match when two people cross.
                    edges.append((difference - overlap, index, key))
                elif elapsed <= 0.18 and difference <= 0.27:
                    alternate = index
            if neighbors == 1 and alternate is not None:
                recrops.append((key, predicted, alternate))
        taken = set()
        assigned = {}
        for _, index, key in sorted(edges):
            if index not in assigned and key not in taken:
                assigned[index] = key
                taken.add(key)
        # Only an isolated one-to-one match can override the appearance check.
        for key, predicted, index in recrops:
            if neighbors_per_box[index] != 1:
                continue
            previous = recent[key].last_signature
            if (
                previous is not None
                and _shared_appearance(predicted, previous, boxes[index], signatures[index]) <= 0.11
            ):
                assigned[index] = key

        for index, (box, appearance) in enumerate(zip(boxes, signatures)):
            key = assigned.get(index)
            if key is None:
                self.serial += 1
                key = self.serial
                track = Track(box, appearance, now)
                # A new crop can still contain most of a neighbor as they separate.
                track.retry = any(_covers_smaller(box, other, 0.3) for other in predictions.values())
            else:
                track = recent[key]
                elapsed = now - track.seen_at
                if elapsed > 1e-6:
                    vx, vy = track.velocity
                    measured = (
                        _translation(track.box, box, 0, 2, vx * elapsed) / elapsed,
                        _translation(track.box, box, 1, 3, vy * elapsed) / elapsed,
                    )
                    track.velocity = tuple((a + b) / 2 for a, b in zip(track.velocity, measured))
                track.appearance = 0.8 * track.appearance + 0.2 * appearance
                track.box = box
                track.seen_at = now
            track.last_signature = appearance
            current[key] = track

        self.recent = recent | current
        if weak_boxes:
            self._bridge(image, current, predictions, boxes, weak_boxes)
        return current

    def _bridge(self, image, current, predictions, strong, weak):
        """Borrow a box only for display. Repeated weak detections cannot keep a track alive."""
        # Require an isolated match in both directions. In particular an overlapping
        # person or a smaller detection inside a strong one must not inherit a label.
        candidates = {}
        for box in weak:
            if any(_covers_smaller(box, other) for other in strong):
                continue
            nearby = [k for k, predicted in predictions.items() if iou(predicted, box) > 0.30]
            if len(nearby) != 1 or nearby[0] in current:
                continue
            key = nearby[0]
            track = self.recent[key]
            if track.retry or not track.label.get("member") or iou(predictions[key], box) < 0.50:
                continue
            signature = fingerprint(image, box)
            if (
                np.abs(signature - track.last_signature).mean() <= 0.12
                and np.abs(signature - track.appearance).mean() <= 0.16
            ):
                candidates.setdefault(key, []).append(box)
        for key, options in candidates.items():
            if len(options) == 1 and not any(_covers_smaller(options[0], t.box) for t in current.values()):
                current[key] = replace(self.recent[key], box=options[0], weak=True)
