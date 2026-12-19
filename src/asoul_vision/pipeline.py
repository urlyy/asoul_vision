"""Joint member and outfit classification from RGB images and person boxes."""

import json

import numpy as np

from .assets import CLASSIFIERS
from .cascade import OutfitReviewer, ReviewedDetector, crops
from .catalog import MEMBERS, load_outfits
from .detector import PersonDetector, session
from .pair_rescue import catalog_confidence

BATCH_SIZE = 4


class Pipeline:
    """Production recognition stack. Disable the cascade for primary-only comparisons."""

    has_adapter = False

    def __init__(self, *, cascade=True):
        self.outfits = load_outfits()
        primary = PersonDetector(size=640)
        self.detector = ReviewedDetector(primary) if cascade else primary
        self.joint = session(CLASSIFIERS[0])
        meta = self.joint.get_modelmeta().custom_metadata_map
        self.pairs = json.loads(meta["pairs"])
        self.side = int(meta["side"])
        self.threshold = float(meta["threshold"])
        self.gap_weight = float(meta["gap_weight"])
        self.has_adapter = meta.get("outfit_adapter") == "ridge-v1"
        ids = set()
        for member, outfit in self.pairs:
            if member not in MEMBERS or self.outfits.get(outfit, {}).get("member") != member:
                raise ValueError(f"主模型的成员与衣款不在目录中或不匹配：{member} / {outfit}")
            if outfit in ids:
                raise ValueError(f"主模型中有重复衣款：{outfit}")
            ids.add(outfit)
        if len(ids) < 2:
            raise ValueError("主模型需要至少两种衣款才能比较分数")
        self.reviewer = OutfitReviewer(self.pairs) if cascade else None

    def _scores(self, image, boxes):
        pixels = crops(image, boxes, self.side)
        outputs = self.joint.run(None, {"rgb": pixels})
        logits = outputs[0]
        if self.reviewer is not None:
            logits, thresholds, weights = self.reviewer.review(
                image, boxes, pixels, logits, self.threshold, self.gap_weight
            )
        else:
            thresholds = np.full(len(boxes), self.threshold)
            weights = np.full(len(boxes), self.gap_weight)
        if not self.has_adapter:
            return logits, thresholds, weights

        # Apply the veto after review so neither a fallback nor the tracker can
        # revive a rejected object. The last column is the acceptance margin.
        if len(outputs) != 2 or outputs[1].shape != (len(boxes), len(self.pairs) + 1):
            raise ValueError("衣款补充模型输出维度错误")
        adjustment = outputs[1]
        thresholds = np.where(adjustment[:, -1] >= 0, thresholds, np.inf)
        # The shipped model only rejects. Older adapters can also adjust
        # class scores. Preserve accepted colour variants on a near tie.
        residual = adjustment[:, :-1]
        if np.any(residual):
            adjusted = logits + residual
            top = np.partition(adjusted, -2, axis=1)[:, -2:]
            keep = (
                (catalog_confidence(logits, weights) >= thresholds)
                & (logits.argmax(1) != adjusted.argmax(1))
                & (top[:, 1] - top[:, 0] < 0.3)
            )
            logits = np.where(keep[:, None], logits, adjusted)
        return logits, thresholds, weights

    def classify(self, image, boxes, *, include_rank=False):
        """Classify each box in order, retaining rejected people with null labels.

        Boxes are (left, top, right, bottom) in the original RGB array. Ranked
        evidence is private to the live tracker and uses the final model's scale.
        """
        people = []
        for start in range(0, len(boxes), BATCH_SIZE):
            batch = boxes[start : start + BATCH_SIZE]
            logits, thresholds, weights = self._scores(image, batch)
            confidence = catalog_confidence(logits, weights)
            for box, scores, strength, threshold, weight in zip(
                batch, logits, confidence, thresholds, weights, strict=True
            ):
                winner = int(scores.argmax())
                member, outfit = self.pairs[winner]
                person = dict(
                    member=None, outfit_id=None, outfit=None, outfit_status="unknown", box=list(map(int, box))
                )
                accepted = strength >= threshold
                if accepted:
                    person.update(
                        member=member,
                        outfit_id=outfit,
                        outfit=self.outfits[outfit]["name"],
                        outfit_status="matched",
                        outfit_score=float(scores[winner]),
                    )
                # Rejected systematic confusions must not be revived by a stale track.
                if include_rank and np.isfinite(threshold) and (
                    accepted
                    or self.reviewer is None
                    or not self.reviewer.specialist.ambiguous(scores[None])[0]
                ):
                    person["_ranked_outfit"] = outfit
                    person["_joint_evidence"] = (
                        {pair[1]: float(score) for pair, score in zip(self.pairs, scores, strict=True)},
                        float(np.partition(scores, -2)[-2]),
                        float(threshold),
                        float(weight),
                    )
                people.append(person)
        return people

    def predict(self, image, *, include_rejected=False):
        """Detect people in an RGB array and return accepted pairs by default."""
        boxes = [box for box, _ in self.detector.boxes(image)]
        people = self.classify(image, boxes)
        if include_rejected:
            return people
        return [person for person in people if person["outfit_id"]]
