"""Joint member and outfit classification from RGB images and person boxes."""

import base64
import json

import numpy as np

from .assets import CLASSIFIERS
from .cascade import OutfitReviewer, ReviewedDetector, crops
from .catalog import MEMBERS, load_outfits
from .detector import PersonDetector, session
from .open_set import OpenSet
from .pair_rescue import catalog_confidence

BATCH_SIZE = 4


class Pipeline:
    """Production recognition stack. Disable the cascade for primary-only comparisons."""

    has_adapter = False
    evidence_width = 152
    open_set = None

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
        if "open_set" in meta:
            self.open_set = OpenSet(meta, self.pairs)
            self.evidence_width = self.open_set.evidence_width
            if self.open_set.joint_members and cascade:
                self.detector.refine = True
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

    def _scores(self, image, boxes, include_features=False):
        pixels = crops(image, boxes, self.side)
        outputs = self.joint.run(None, {"rgb": pixels})
        logits = outputs[0]
        if self.reviewer is not None:
            independent = np.zeros(len(boxes), dtype=bool)
            logits, thresholds, weights = self.reviewer.review(
                image, boxes, pixels, logits, self.threshold, self.gap_weight, independent=independent,
            )
        else:
            thresholds = np.full(len(boxes), self.threshold)
            weights = np.full(len(boxes), self.gap_weight)
        if self.open_set is not None:
            if (len(outputs) != 3 or outputs[1].shape != (len(boxes), self.evidence_width)
                    or outputs[2].shape != (len(boxes), 1536)):
                raise ValueError("成员与衣款可见度输出维度错误")

            def review(views):
                return self.joint.run(None, {"rgb": views})[1]

            decisions = [
                self.open_set.decide(
                    head, crop, box, int(i), base, self.pairs[i][0], final_score=score, review=review,
                )
                for head, crop, box, i, base, score in zip(
                    outputs[1], pixels, boxes, logits.argmax(1), outputs[0], logits.max(1), strict=True
                )
            ]
            if self.reviewer is not None and self.open_set.dual_style:
                self._review_unknowns(
                    pixels, outputs[0], outputs[1], logits, thresholds, weights, decisions, independent
                )
            return logits, thresholds, weights, decisions, outputs[2] if include_features else None
        if not self.has_adapter:
            return logits, thresholds, weights, [None] * len(boxes), None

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
        return logits, thresholds, weights, [None] * len(boxes), None

    def _review_unknowns(self, pixels, primary, heads, logits, thresholds, weights, decisions, independent):
        """Check named candidates against calibrated catalog scores before announcing novelty."""
        for j, decision in enumerate(decisions):
            if decision is None or decision[0] != "unknown":
                continue
            winner = int(logits[j].argmax())
            if not self.open_set.check_catalog(heads[j], decision[1], self.pairs[winner][0]):
                continue
            # Raw reviewer logits are not on the primary classifier's scale.
            scores = logits[j : j + 1]
            strength = catalog_confidence(scores, weights[j])[0]
            if winner != primary[j].argmax():
                if strength < thresholds[j] and primary[j].max() < self.open_set.low:
                    decisions[j] = ("rejected", None)
                continue
            if self.reviewer.specialist.ambiguous(scores)[0]:
                continue
            # The cascade can pass through the primary row unchanged. A single
            # classifier's vote is never independent confirmation of itself.
            if independent[j] and strength >= 1.5 * thresholds[j]:
                decisions[j] = None
                continue
            verified = self._verify_outfit(pixels[j], winner)
            if verified is not None:
                logits[j] = verified
                thresholds[j], weights[j] = self.reviewer.threshold, self.reviewer.gap_weight
                decisions[j] = None

    def _verify_outfit(self, crop, winner):
        """A weak full-body match needs independent, readable upper-body support."""
        upper = self.open_set.upper_view(crop)
        scores, evidence, _ = self.joint.run(None, {"rgb": upper[None]})
        member = self.pairs[winner][0]
        if scores[0].argmax() != winner or scores[0, winner] < self.open_set.low:
            return None
        if not self.open_set.check_catalog(evidence[0], member, member, local=True):
            return None
        review = self.reviewer
        if review.side != self.side:
            return None
        logits = review.net.run(None, {"rgb": upper[None]})[0]
        if (logits[0].argmax() == winner and not review.specialist.ambiguous(logits)[0]
                and catalog_confidence(logits, review.gap_weight)[0] >= review.threshold):
            return logits[0]
        return None

    def classify(self, image, boxes, *, include_rank=False, include_features=False):
        """Classify each box in order, retaining rejected people with null labels.

        Boxes are (left, top, right, bottom) in the original RGB array. Ranked
        evidence is private to the live tracker and uses the final model's scale.
        """
        people = []
        for start in range(0, len(boxes), BATCH_SIZE):
            batch = boxes[start : start + BATCH_SIZE]
            logits, thresholds, weights, decisions, features = self._scores(image, batch, include_features)
            confidence = catalog_confidence(logits, weights)
            for index, (box, scores, strength, threshold, weight, decision) in enumerate(zip(
                batch, logits, confidence, thresholds, weights, decisions, strict=True
            )):
                winner = int(scores.argmax())
                member, outfit = self.pairs[winner]
                person = dict(
                    member=None, outfit_id=None, outfit=None, outfit_status="rejected", box=list(map(int, box))
                )
                if decision is not None:
                    person["outfit_status"], person["member"] = decision
                    if include_rank and decision == ("unknown", member) and self.open_set.dual_style:
                        # Advise the tracker to wait longer. Do not pass it a
                        # ranked label that could revive a rejected outfit.
                        cutoff = (self.open_set.borderline if threshold == self.threshold and weight == self.gap_weight
                                  else 1.5 * threshold)
                        person["_catalog_conflict"] = bool(strength >= cutoff)
                    if features is not None and person["member"]:
                        vector = features[index, :768]
                        quantized = (vector * (127 / max(abs(vector).max(), 1e-6))).round().astype("int8")
                        person["appearance"] = base64.b64encode(quantized.tobytes()).decode("ascii")
                    people.append(person)
                    continue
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

    def predict(self, image, *, include_rejected=False, include_features=False):
        """Return known outfits and named unknowns. Rejections are opt-in."""
        boxes = [box for box, _ in self.detector.boxes(image)]
        people = self.classify(image, boxes, include_features=include_features)
        if include_rejected:
            return people
        return [person for person in people if person["member"]]
