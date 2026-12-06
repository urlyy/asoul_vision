import json
import numpy as np
from .assets import ROOT
from .detector import PersonDetector
from .features import CCIP_MEAN, CCIP_STD, DINO_MEAN, DINO_STD, Encoders, encode_pixels
from .member import member_acceptance_score, member_candidates, prescreen_members
from .neural import NeuralOutfits
from .palette import describe_palette
from .recognition import recognize_outfits


class Pipeline:
    def __init__(self, snapshot=None):
        with np.load(snapshot or ROOT/"models/wardrobe.npz", allow_pickle=False) as archive:
            self.model = dict(archive)
        self.detector = PersonDetector(size=640)
        self.encoders = Encoders()
        self.neural = NeuralOutfits(self.model) if "neural_mobile_onnx" in self.model else None
        self.palette_fallback = set(self.model.get("palette_fallback_labels", ()))
        self.outfits = {o["id"]:o for o in json.loads((ROOT/"dataset/outfits.json").read_text("utf8"))}

    def classify(self, image, boxes, *, include_rank=False):
        if not boxes:
            return []
        patches = [image[y:b, x:r] for x, y, r, b in boxes]
        head = [encode_pixels(patch, 384, CCIP_MEAN, CCIP_STD) for patch in patches]
        members, scores, similarity = member_candidates(self.encoders.identify(head), self.model)
        people = [dict(member=None, outfit_id=None, outfit=None, box=list(map(int, box))) for box in boxes]
        plausible = np.flatnonzero(prescreen_members(similarity, self.model))
        if not len(plausible):
            return people
        body = [encode_pixels(patches[i], 224, DINO_MEAN, DINO_STD) for i in plausible]
        garments = self.encoders.describe(body)
        combined = member_acceptance_score(members[plausible], similarity[plausible], garments, self.model)
        accepted = combined >= float(self.model["member_threshold"])
        indices = plausible[accepted]
        accepted_garments = garments[accepted]
        if getattr(self, "neural", None) is not None:
            known = self.neural.classify([patches[i] for i in indices], members[indices], scores[indices],
                                         include_rank=include_rank)
            unresolved = [i for i, person in enumerate(known) if self.palette_fallback and person["outfit_id"] is None]
            if unresolved:
                boxes_to_check = indices[unresolved]
                palettes = np.stack([describe_palette(patches[i]) for i in boxes_to_check])
                fallback = recognize_outfits(accepted_garments[unresolved], members[boxes_to_check],
                                             scores[boxes_to_check], self.model, palettes, include_rank=include_rank)
                for i, person in zip(unresolved, fallback):
                    if person["outfit_id"] in self.palette_fallback:
                        known[i] = person
        else:
            palettes = None
            if len(indices) and "outfit_palette_weights" in self.model:
                palettes = np.stack([describe_palette(patches[i]) for i in indices])
            known = recognize_outfits(accepted_garments, members[indices], scores[indices], self.model, palettes,
                                      include_rank=include_rank)
        for i, person in zip(indices, known):
            person["outfit"] = self.outfits.get(person["outfit_id"], {}).get("name")
            people[i].update(person)
        return people

    def predict(self, image, *, include_rejected=False):
        boxes = [box for box,_ in self.detector.boxes(image)]
        people = self.classify(image, boxes)
        return people if include_rejected else [person for person in people if person["member"]]
