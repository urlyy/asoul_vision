"""Secondary person and outfit checks for difficult frames in the default pipeline."""

import json
from copy import copy

import cv2
import numpy as np

from .assets import CLASSIFIERS, DETECTORS, MODEL_DIR, REVIEW_POLICY
from .detector import PersonDetector, session
from .pair_rescue import catalog_confidence
from .tracking import iou

_, REVIEW_MODEL, VISIBILITY_MODEL = CLASSIFIERS
SHADOW_LUT = np.round(255 * (np.arange(256) / 255) ** 0.6).astype(np.uint8)


def familiarity_features(logits):
    """Features for the balanced ridge fit. A positive prediction requests a second opinion."""
    best = np.partition(logits, -2, axis=1)[:, -2:]
    return np.column_stack(
        [logits, best[:, 1], best[:, 0], np.logaddexp.reduce(logits, axis=1), logits.std(axis=1)]
    )


def unfamiliar(logits, coef, intercept):
    return familiarity_features(logits) @ coef + intercept > 0.0


def distinct(a, b):
    """Reject additional views of an already detected person, including nested boxes."""
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return common < 0.70 * smaller and iou(a, b) < 0.35


class ReviewedDetector:
    """Keep strong detections. Confirm weak proposals and look for missed people at 960."""

    refine = False

    def __init__(self, primary, confirm=None):
        self.primary = primary
        self.model_name = primary.model_name
        self.model = primary.model
        self.threshold = primary.threshold
        self.primary.threshold = 0.20
        self.check = confirm if confirm is not None else PersonDetector(DETECTORS[1], size=640)
        self.check.threshold = 0.20
        # Keep separate frame caches. Alternating shapes on one CUDA session is costly.
        self.zoom = copy(primary)
        self.zoom.size = 960
        self.zoom.threshold = self.threshold
        self.zoom_wrapper = None
        if next(iter(primary.model.get_providers()), None) == "CUDAExecutionProvider":
            self.zoom.model = None

    def _zoom_boxes(self, image):
        if self.zoom.model is None:
            model = session(self.zoom.model_name)
            if self.zoom_wrapper is not None:
                model = self.zoom_wrapper(model)
            self.zoom.model = model
        return self.zoom.boxes(image)

    def warmup_fallbacks(self, image):
        """Prepare both optional detector paths before desktop capture starts."""
        self.check.boxes(image)
        self._zoom_boxes(image)

    def boxes_with_weak(self, image):
        proposals = self.primary.boxes(image)
        accepted = [(b, s) for b, s in proposals if s >= self.threshold]
        low_light = (
            self.refine and image.shape[1] > image.shape[0]
            and cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_RGB2GRAY).mean() < 64
        )
        if not low_light and accepted and len(accepted) == len(proposals) and not self._needs_review(accepted):
            return accepted, []
        check = [(b, s) for b, s in proposals if s < self.threshold]
        if low_light:
            shadows = self.check.boxes(image, proposal_floor=0.03)
            refs = [(b, s) for b, s in shadows if s >= self.check.threshold]
        else:
            refs = self.check.boxes(image)
        weak = []
        pairs = []
        for box, score in check:
            overlaps = [(b, s) for b, s in refs if iou(box, b) >= 0.50]
            if any(s >= self.threshold for _, s in overlaps):
                if all(distinct(box, other) for other, _ in accepted):
                    accepted.append((box, score))
            else:
                weak.append((box, score))
                pairs.extend((box, b) for b, _ in overlaps)
        # Two weak views alone cannot start a track. Require the same person at
        # a larger scale, and never add a nested view of an accepted detection.
        if pairs:
            for box, score in self._zoom_boxes(image):
                if any(iou(box, a) >= 0.50 and iou(box, b) >= 0.50 for a, b in pairs) and all(
                    distinct(box, other) for other, _ in accepted
                ):
                    accepted.append((box, score))
        # With no confirmed detection, let s propose independently. Require two
        # strong views and retain the proposing detector's framing.
        if not accepted:
            candidates = [(b, s) for b, s in refs if s >= self.threshold]
            if candidates:
                enlarged = self._zoom_boxes(image)
                for box, score in candidates:
                    if any(iou(box, other) >= 0.50 for other, _ in enlarged) and all(
                        distinct(box, other) for other, _ in accepted
                    ):
                        accepted.append((box, score))
        if self._needs_review(accepted):
            accepted = self._align(accepted, refs)
        if low_light:
            accepted.extend(self._recover_shadows(image, accepted, weak, shadows))
        weak = [(b, s) for b, s in weak if all(distinct(b, a) for a, _ in accepted)]
        return accepted, weak

    def _recover_shadows(self, image, accepted, weak, proposals):
        """Re-detect unmatched proposals at a larger scale and a second exposure.

        Low scores only locate regions. Keep the full-frame geometry for
        classification on the unmodified image, never the brightened tile.
        """
        width = image.shape[1]
        span = width // 2
        recovered = []
        tiles = {}
        for box, _ in proposals:
            if not all(distinct(box, other) for other, _ in accepted + recovered):
                continue
            left, top, right, bottom = box
            if right - left > span or right - left < 80 or bottom - top < 160:
                continue
            start = min(max(0, (left + right - span) // 2), width - span)
            match = next((b for b, _ in weak if iou(box, b) >= 0.5), None)
            detector = self.primary if match else self.check
            key = (start, detector)
            if key not in tiles:
                if len(tiles) >= 2:
                    continue
                tile = cv2.LUT(image[:, start:start + span], SHADOW_LUT)
                tiles[key] = [
                    ((x + start, y, r + start, b), s)
                    for (x, y, r, b), s in detector.boxes(tile)
                ]
            target = match or box
            for candidate, confidence in tiles[key]:
                if (confidence >= (self.threshold if match else max(0.60, self.threshold))
                        and iou(candidate, target) >= 0.60
                        and all(distinct(target, other) for other, _ in accepted + recovered)):
                    recovered.append((target, confidence))
                    break
        return recovered

    def _needs_review(self, detections):
        return self.refine and bool(detections) and (len(detections) > 1 or detections[0][1] < 0.70)

    @staticmethod
    def _align(detections, refs):
        """Average a displaced box only when no other person competes for that reference."""
        result = []
        for box, score in detections:
            candidates = [(b, s) for b, s in refs if s >= 0.45 and 0.40 <= iou(b, box) <= 0.75]
            if len(candidates) == 1:
                other, confidence = candidates[0]
                if confidence >= score - 0.08 and sum(iou(other, q) > 0.35 for q, _ in detections) == 1:
                    box = tuple(round((u + v) / 2) for u, v in zip(box, other, strict=True))
            result.append((box, score))
        return result

    def additional_people(self, image, detections):
        """Independent proposals for video. Live must verify continuity before using one."""
        candidates = []
        for box, score in self.check.boxes(image):
            if score >= self.threshold and all(distinct(box, other) for other, _ in detections + candidates):
                candidates.append((box, score))
        return candidates

    def boxes(self, image):
        accepted, _ = self.boxes_with_weak(image)
        if self._needs_review(accepted):
            # A still image cannot use the two-frame confirmation available to Live.
            for box, score in self.additional_people(image, accepted):
                if score > 0.80 and any(s > 0.65 and iou(box, b) > 0.60 for b, s in self._zoom_boxes(image)):
                    accepted.append((box, score))
        return accepted


def crops(image, boxes, side):
    return np.stack(
        [cv2.resize(image[y:b, x:r], (side, side), interpolation=cv2.INTER_AREA) for x, y, r, b in boxes]
    )


class OutfitReviewer:
    """Run the second classifier only for uncertain primary predictions."""

    def __init__(self, pairs):
        self.net = session(REVIEW_MODEL)
        meta = self.net.get_modelmeta().custom_metadata_map
        if json.loads(meta["pairs"]) != pairs:
            raise ValueError("复核模型与主模型的成员和衣款顺序不一致")
        self.side = int(meta["side"])
        self.threshold = float(meta["threshold"])
        self.gap_weight = float(meta["gap_weight"])
        self.defer_below = float(meta["defer_below"])
        self.specialist = VisibilityCheck(pairs)

    def review(self, image, boxes, pixels, scores, threshold, gap_weight, *, independent=None):
        strength = catalog_confidence(scores, gap_weight)
        defer = strength < self.defer_below
        defer |= unfamiliar(scores, self.specialist.coef, self.specialist.intercept)
        selected = np.flatnonzero(defer)
        thresholds = np.full(len(scores), threshold, dtype=float)
        weights = np.full(len(scores), gap_weight, dtype=float)
        if len(selected):
            batch = (
                pixels[selected]
                if self.side == pixels.shape[1]
                else crops(image, [boxes[i] for i in selected], self.side)
            )
            revised = self.net.run(None, {"rgb": batch})[0]
            original = scores[selected]
            scores = scores.copy()
            scores[selected] = revised
            thresholds[selected] = self.threshold
            weights[selected] = self.gap_weight
            reverted = self.specialist.check(
                selected,
                pixels,
                original,
                strength[selected],
                threshold,
                gap_weight,
                scores,
                thresholds,
                weights,
            )
            if independent is not None:
                independent[selected] = True
                independent[reverted] = False
        return scores, thresholds, weights


class VisibilityCheck:
    """Corroborate a rejected proposal. Do not overrule an accepted review."""

    def __init__(self, pairs):
        config = json.loads((MODEL_DIR / REVIEW_POLICY).read_text("utf8"))
        if config["pairs"] != pairs:
            raise ValueError("复核配置与衣款目录不一致")
        self.coef = np.asarray(config["coef"], dtype=np.float64)
        self.intercept = float(config["intercept"])
        if self.coef.shape != (len(pairs) + 4,):
            raise ValueError("复核特征数量不一致")
        self.confusions = config["confusions"]
        self.net = session(VISIBILITY_MODEL)
        meta = self.net.get_modelmeta().custom_metadata_map
        if json.loads(meta["pairs"]) != pairs:
            raise ValueError("局部模型与衣款目录不一致")
        self.side = int(meta["side"])
        self.weight = float(meta["gap_weight"])
        self.threshold = float(meta["threshold"])
        self.minimum = max(self.threshold, float(config["minimum"]))

    def ambiguous(self, scores):
        top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
        blocked = np.zeros(len(scores), dtype=bool)
        for wrong, rival in self.confusions:
            blocked |= (top[:, 0] == wrong) & (top == rival).any(1)
        return blocked

    def check(
        self, selected, pixels, primary, strength, base_threshold, base_weight, scores, thresholds, weights
    ):
        reviewed = scores[selected]
        confidence = catalog_confidence(reviewed, weights[selected])
        missing = np.flatnonzero(confidence < thresholds[selected])
        if not len(missing):
            return missing
        if pixels.shape[1] != self.side:
            raise ValueError("主模型与局部模型的输入尺寸不一致")
        ids = selected[missing]
        candidates = reviewed[missing]
        local = self.net.run(None, {"rgb": pixels[ids]})[0]
        votes = catalog_confidence(local, self.weight)
        winner = candidates.argmax(1)
        agree = winner == local.argmax(1)
        # A known systematic confusion can fool all three heads. Keep the
        # rejection when the competing label is still among the best five.
        agree &= ~self.ambiguous(candidates)
        # A clear partial view can restore a label without primary agreement.
        visible = agree & (votes >= self.minimum)
        # Otherwise require unanimous top choices, a primary acceptance, and
        # independent support in both other models' own calibrated scales.
        unanimous = (
            agree
            & ~visible
            & (winner == primary[missing].argmax(1))
            & (strength[missing] >= base_threshold)
            & (confidence[missing] >= 0.5 * thresholds[ids])
            & (votes >= 0.5 * self.threshold)
        )
        scores[ids[visible]] = local[visible]
        weights[ids[visible]] = self.weight
        thresholds[ids[visible]] = self.minimum
        scores[ids[unanimous]] = primary[missing[unanimous]]
        weights[ids[unanimous]] = base_weight
        thresholds[ids[unanimous]] = base_threshold
        return ids[unanimous]
