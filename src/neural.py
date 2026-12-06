"""Run the calibrated neural wardrobe with the existing open-set member verifier."""
import cv2
import numpy as np
import onnxruntime as ort
from .detector import session
from .features import DINO_MEAN, DINO_STD, Encoders, encode_pixels, normalized
from .outfit_specialist import BirthdaySpecialist, WeddingSpecialist
from .outfit_variant import describe_variant
from .recognition import match


class NeuralOutfits:
    def __init__(self, model):
        cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        self.mix = float(model["neural_mix"])
        self.mobile = session("MobileNet outfit", use_gpu=cuda, graph=model.pop("neural_mobile_onnx").tobytes())
        graph = model.pop("neural_vit_onnx", None)
        # DirectML ViT can fault when run on the live classification thread.
        self.vit = session("ViT outfit", use_gpu=cuda, graph=graph.tobytes()) if self.mix else None
        self.classes = model["neural_labels"]
        self.owners = model["neural_members"]
        self.mobile_refs = model["neural_mobile_refs"]
        self.vit_refs = model["neural_vit_refs"]
        self.threshold = float(model["neural_threshold"])
        self.slope = float(model["neural_gap_weight"])
        self.pair = np.searchsorted(self.classes, model["neural_pair_labels"])
        self.pair_owner = str(self.owners[self.pair[0]])
        self.weights = model["neural_pair_weights"]
        self.bias = float(model["neural_pair_bias"])
        self.local_margin = float(model["neural_pair_margin"])
        self.relaxation = float(model["neural_pair_relaxation"])
        self.family_gap = float(model["neural_pair_family_gap"])
        self.recovery = model.get("neural_consensus_thresholds")
        self.recovery_gap = float(model.get("neural_consensus_margin", np.inf))
        self.wedding = (WeddingSpecialist(model, self.classes, self.owners, gpu=cuda)
                        if "neural_wedding_onnx" in model else None)
        self.birthday = BirthdaySpecialist(model) if "neural_birthday_label" in model else None
        self.fast_floor = float(model.get("neural_fast_floor", np.inf))
        self.fast_gap = float(model.get("neural_fast_gap", np.inf))
        self.fast_excluded = np.isin(self.classes, model.get("neural_fast_excluded", []))

    def _refine(self, row, patch, owner):
        if owner != self.pair_owner:
            return
        winner = row.argmax()
        if winner not in self.pair:
            return
        peak = float(row[winner])
        gap = peak - float(np.partition(row, -2)[-2])
        confidence = peak + self.slope * gap
        if confidence < self.threshold:
            outside_pair = (self.owners == owner) & ~np.isin(np.arange(len(row)), self.pair)
            if confidence < self.threshold - self.relaxation or peak - row[outside_pair].max() < self.family_gap:
                return
        evidence = float(describe_variant(patch) @ self.weights + self.bias)
        if abs(evidence) < self.local_margin:
            return
        chosen = self.pair[int(evidence <= 0)]
        row[winner], row[chosen] = row[chosen], row[winner]
        if confidence < self.threshold:
            row[chosen] += (self.threshold - confidence + 1e-6) / (1 + self.slope)

    def classify(self, crops, members, member_scores, *, include_rank=False):
        if not crops:
            return []
        pixels = np.stack([cv2.resize(crop, (176, 176), interpolation=cv2.INTER_AREA) for crop in crops])
        mobile_in = np.stack([encode_pixels(crop, 176, DINO_MEAN, DINO_STD) for crop in pixels])
        own = self.owners == members[:, None]
        mobile = np.where(own, normalized(Encoders.run(self.mobile, mobile_in)) @ self.mobile_refs.T, -2.)
        scores = mobile.copy()
        fast = np.zeros(len(members), dtype=bool)
        vit = mobile.copy()
        if self.vit is not None:
            if np.isfinite(self.fast_floor) and mobile.shape[1] > 1:
                top_two = np.partition(mobile, -2, axis=1)[:, -2:]
                fast = ((top_two[:, 1] >= self.fast_floor)
                        & (top_two[:, 1] - top_two[:, 0] >= self.fast_gap)
                        & ~self.fast_excluded[mobile.argmax(axis=1)])
            if (~fast).any():
                vit[~fast] = Encoders.run(self.vit, pixels[~fast]) @ self.vit_refs.T
                scores[~fast] = np.where(own[~fast], (1 - self.mix) * mobile[~fast] + self.mix * vit[~fast], -2.)
        people, ranked = [], []
        for index, (row, patch, member, member_score) in enumerate(zip(scores, pixels, members, member_scores)):
            label = dict(member=str(member), member_score=float(member_score), outfit_id=None, outfit_status="unknown")
            own = self.owners == member
            winner = None
            if own.any():
                self._refine(row, patch, member)
                candidate, top, gap = match(row[None, own], self.classes[own])
                label["outfit_score"] = float(top[0])
                winner = str(candidate[0])
                boundary = self.threshold
                if not fast[index] and self.recovery is not None and gap[0] >= self.recovery_gap:
                    column = np.searchsorted(self.classes, candidate[0])
                    if (self.recovery[column] < boundary
                            and candidate[0] == self.classes[own][mobile[index, own].argmax()]
                            and candidate[0] == self.classes[own][vit[index, own].argmax()]):
                        boundary = self.recovery[column]
                accepted = fast[index] or float(top[0]) + self.slope * float(gap[0]) >= boundary
                if accepted or (self.birthday is not None and self.birthday.confirms(winner, top[0], patch)):
                    label.update(outfit_id=winner, outfit_status="matched")
            people.append(label)
            ranked.append(winner)
        if self.wedding is not None:
            self.wedding.confirm(people, ranked, crops, mobile_in)
        if include_rank:
            for label, winner in zip(people, ranked):
                if winner is not None:
                    label["_ranked_outfit"] = winner
        return people

