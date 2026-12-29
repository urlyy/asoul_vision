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


def _camera_motion(previous, current, shape, boxes):
    """Estimate pan and zoom from background corners on a fixed-size preview."""
    h, w = current.shape
    sy, sx = shape[0] / h, shape[1] / w
    mask = np.full_like(previous, 255)
    for x, y, r, b in boxes:
        cv2.rectangle(mask, (int(x / sx), int(y / sy)), (int(r / sx), int(b / sy)), 0, -1)
    points = cv2.goodFeaturesToTrack(previous, 80, 0.01, 6, mask=mask)
    if points is None or len(points) < 10:
        return None
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(15, 15), maxLevel=2
    )
    valid = (status.ravel() == 1) & (error.ravel() < 20)
    if valid.sum() < 10:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(
        points[valid], moved[valid], ransacReprojThreshold=1.5, maxIters=100
    )
    if transform is None or inliers.sum() < max(8, valid.sum() * 0.65):
        return None
    scale, rotation, dx = transform[0]
    dy = transform[1, 2]
    if not (0.8 <= scale <= 1.25 and abs(rotation) < 0.04 and abs(dx) < w / 4 and abs(dy) < h / 4):
        return None
    return float(scale), float(dx * sx), float(dy * sy)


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
        self.camera_frame = None

    def clear(self):
        self.recent.clear()
        self.camera_frame = None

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
        alternatives = []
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
                    alternate = (index, overlap, difference)
            if neighbors == 1 and alternate is not None:
                alternatives.append((key, *alternate))
        taken = set()
        assigned = {}
        for _, index, key in sorted(edges):
            if index not in assigned and key not in taken:
                assigned[index] = key
                taken.add(key)
        # Only an isolated one-to-one match can override the appearance check.
        for key, index, overlap, difference in alternatives:
            if neighbors_per_box[index] != 1:
                continue
            track = recent[key]
            previous = track.last_signature
            if previous is None:
                continue
            # During a turn the running appearance can lag behind the last
            # strong detection. Extending an unknown track could delay a retry.
            signature = signatures[index]
            gradual = (
                track.label.get("member")
                and overlap >= 0.70
                and difference <= 0.20
                and np.abs(previous - signature).mean() <= 0.14
            )
            if gradual or _shared_appearance(predictions[key], previous, boxes[index], signature) <= 0.11:
                assigned[index] = key

        # Use BoT-SORT's background motion compensation only on a miss. Never
        # move a displayed box to a prediction or wait for another observation.
        previous_frame = self.camera_frame
        self.camera_frame = None
        if boxes:
            gray = cv2.cvtColor(cv2.resize(image, (256, 144)), cv2.COLOR_RGB2GRAY)
            self.camera_frame = gray, image.shape, now
            if previous_frame is not None and len(assigned) < len(boxes):
                old, shape, when = previous_frame
                if shape == image.shape and 0 < now - when <= 0.18:
                    prior = {k: t for k, t in recent.items() if t.seen_at == when}
                    if prior.keys() - set(assigned.values()):
                        self._recover(old, gray, shape, prior, boxes, signatures, assigned)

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

    @staticmethod
    def _recover(old, gray, shape, prior, boxes, signatures, assigned):
        """Only rescue unique matches with consistent appearance in both views."""
        motion = _camera_motion(old, gray, shape, (t.box for t in prior.values()))
        if motion is None:
            return
        scale, dx, dy = motion
        candidates = []
        neighbors = [0] * len(boxes)
        for key, track in prior.items():
            x, y, r, b = track.box
            projected = (x * scale + dx, y * scale + dy, r * scale + dx, b * scale + dy)
            overlaps = [iou(projected, box) for box in boxes]
            matches = [i for i, overlap in enumerate(overlaps) if overlap > 0.30]
            for i in matches:
                neighbors[i] += 1
            if len(matches) == 1 and overlaps[matches[0]] >= 0.50:
                candidates.append((key, matches[0]))
        for key, i in candidates:
            if neighbors[i] != 1 or i in assigned or key in assigned.values():
                continue
            track = prior[key]
            if (
                np.abs(signatures[i] - track.appearance).mean() <= 0.16
                and np.abs(signatures[i] - track.last_signature).mean() <= 0.14
            ):
                assigned[i] = key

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
