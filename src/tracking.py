"""Short track continuity without carrying a label across an appearance change."""
from dataclasses import dataclass, field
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
    return cv2.resize(crop, (8, 12), interpolation=cv2.INTER_AREA).astype("f4") / 255.


@dataclass
class Track:
    box: tuple
    appearance: np.ndarray
    seen_at: float
    velocity: tuple = (0., 0.)
    label: dict = field(default_factory=dict)
    classified_at: float = float("-inf")
    outfit_history: OutfitHistory = field(default_factory=OutfitHistory)


class Tracks:
    def __init__(self):
        self.frame = 0
        self.serial = 0
        self.recent = {}

    def clear(self):
        self.recent.clear()

    def update(self, image, boxes, *, timestamp=None):
        self.frame += 1
        now = self.frame / 30 if timestamp is None else timestamp
        current = {}
        signatures = [fingerprint(image, box) for box in boxes]
        recent = {key: track for key, track in self.recent.items()
                  if 0 <= now - track.seen_at <= 8 / 30 + 1e-6}
        edges = []
        for key, track in recent.items():
            elapsed = now - track.seen_at
            dx, dy = (speed * elapsed for speed in track.velocity)
            predicted = tuple(edge + shift for edge, shift in zip(track.box, (dx, dy, dx, dy)))
            for index, box in enumerate(boxes):
                overlap = iou(predicted, box)
                if overlap > .40 and np.abs(track.appearance - signatures[index]).mean() <= .16:
                    edges.append((-overlap, index, key))
        taken = set()
        assigned = {}
        for _, index, key in sorted(edges):
            if index not in assigned and key not in taken:
                assigned[index] = key
                taken.add(key)

        for index, (box, appearance) in enumerate(zip(boxes, signatures)):
            key = assigned.get(index)
            if key is None:
                self.serial += 1
                key = self.serial
                track = Track(box, appearance, now)
            else:
                track = recent[key]
                elapsed = now - track.seen_at
                if elapsed > 1e-6:
                    measured = ((box[0] - track.box[0]) / elapsed, (box[1] - track.box[1]) / elapsed)
                    track.velocity = tuple((a + b) / 2 for a, b in zip(track.velocity, measured))
                track.appearance = .8 * track.appearance + .2 * appearance
                track.box = box
                track.seen_at = now
            current[key] = track

        self.recent = recent | current
        return current

