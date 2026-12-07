import json
import cv2
import numpy as np
from pathlib import Path
from .assets import ROOT, MODEL_DIR
from .detector import PersonDetector, session
from .features import CCIP_MEAN, CCIP_STD, DINO_MEAN, DINO_STD, Encoders, encode_pixels
from .member import member_acceptance_score, member_candidates, prescreen_members
from .neural import NeuralOutfits
from .palette import describe_palette
from .recognition import independent_outfits, recognize_outfits


class CatalogOutfits:
    def __init__(self, path):
        self.net = session(path.name, graph=str(path))
        metadata = {k: json.loads(v) for k,v in self.net.get_modelmeta().custom_metadata_map.items()}
        self.side = metadata["side"]
        self.classes = metadata["classes"]
        self.threshold = metadata["threshold"]
        self.gap_weight = metadata["gap_weight"]

    def classify(self, crops, members, member_scores, *, include_rank=False):
        if not crops:
            return []
        pixels = np.stack([cv2.resize(p, (self.side,self.side), interpolation=cv2.INTER_AREA) for p in crops])
        scores = self.net.run(None, {"rgb":pixels})[0]
        top = np.partition(scores,-2,axis=1)[:,-2:]
        confidence = top[:,1] + self.gap_weight*(top[:,1]-top[:,0])
        result = []
        for index, winner in enumerate(scores.argmax(1)):
            candidate = self.classes[winner]
            outfit = candidate if confidence[index] > self.threshold else None
            label = dict(member=str(members[index]), member_score=float(member_scores[index]),
                         outfit_id=outfit, outfit_score=float(top[index,1]),
                         outfit_status="matched" if outfit else "unknown")
            if include_rank:
                label["_ranked_outfit"] = candidate
            result.append(label)
        return result


class Pipeline:
    def __init__(self, snapshot=None):
        with np.load(snapshot or ROOT/"models/wardrobe.npz", allow_pickle=False) as archive:
            self.model = dict(archive)
        if "independent_refs" in self.model:
            self.independent_model = {
                key.removeprefix("independent_"): value
                for key, value in self.model.items() if key.startswith("independent_")
            }
            self.independent_model["independent_threshold"] = self.model["independent_threshold"]
            self.independent_model["independent_gap_weight"] = self.model["independent_gap_weight"]
        self.detector = PersonDetector(size=640)
        self.encoders = Encoders()
        catalog = MODEL_DIR / "outfits.onnx"
        default_snapshot = snapshot is None or Path(snapshot).resolve() == (MODEL_DIR/"wardrobe.npz").resolve()
        if default_snapshot and catalog.is_file():
            self.neural = CatalogOutfits(catalog)
            self.palette_fallback = set()
        else:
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
        garments = None
        if "independent_threshold" in self.model:
            body = [encode_pixels(patch, 224, DINO_MEAN, DINO_STD) for patch in patches]
            garments = self.encoders.describe(body)
            combined = member_acceptance_score(members, similarity, garments, self.model)
            verified = prescreen_members(similarity, self.model) & (combined >= self.model["member_threshold"])
            rejected = np.flatnonzero(~verified)
            if len(rejected):
                independent_model = getattr(self, "independent_model", self.model)
                labels, accepted = independent_outfits(garments[rejected], independent_model)
                for index, label in zip(rejected[accepted], labels[accepted]):
                    people[index].update(
                        outfit_id=str(label), outfit=self.outfits.get(label, {}).get("name"),
                        member_candidates=sorted(set(independent_model["candidate_members"][
                            independent_model["candidate_labels"] == label
                        ].tolist())),
                    )
        if not len(plausible):
            return people
        if garments is None:
            body = [encode_pixels(patches[i], 224, DINO_MEAN, DINO_STD) for i in plausible]
            garments = self.encoders.describe(body)
        else:
            garments = garments[plausible]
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
        return people if include_rejected else [person for person in people if person["member"] or person["outfit_id"]]
