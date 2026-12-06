"""Confirm the pink wedding dress only when the main wardrobe proposes its family."""
from functools import cached_property
import numpy as np
from .birthday_color import describe as describe_birthday
from .detector import session
from .features import Encoders, normalized
from .wedding_color import describe


class BirthdaySpecialist:
    def __init__(self, snapshot):
        self.label = str(snapshot["neural_birthday_label"])
        self.weights = snapshot["neural_birthday_weights"]
        self.bias = float(snapshot["neural_birthday_bias"])
        self.floor = float(snapshot["neural_birthday_floor"])
        self.margin = float(snapshot["neural_birthday_margin"])

    def confirms(self, outfit, peak, pixels):
        return (outfit == self.label and peak >= self.floor
                and describe_birthday(pixels) @ self.weights + self.bias >= self.margin)


class WeddingSpecialist:
    def __init__(self, snapshot, classes, owners, *, gpu):
        self.graph = snapshot.pop("neural_wedding_onnx").tobytes()
        self.gpu = gpu
        self.refs = snapshot["neural_wedding_refs"]
        self.pink, self.white = map(str, snapshot["neural_wedding_labels"])
        self.pink_index, self.white_index = (int(np.flatnonzero(classes == label)[0])
                                             for label in (self.pink, self.white))
        self.owner = owners[self.pink_index]
        self.member_classes = owners == self.owner
        self.color = snapshot["neural_wedding_color"]
        self.color_floor = float(snapshot["neural_wedding_color_floor"])
        self.pair_margin = float(snapshot["neural_wedding_pair_margin"])
        self.threshold = float(snapshot["neural_wedding_threshold"])
        self.slope = float(snapshot["neural_wedding_gap_weight"])

    @cached_property
    def encoder(self):
        model = session("Wedding outfit", use_gpu=self.gpu, graph=self.graph)
        self.graph = None
        return model

    def confirm(self, people, ranked, crops, prepared):
        could_match = [
            i for i, (person, outfit) in enumerate(zip(people, ranked))
            if person["member"] == self.owner and person["outfit_id"] != self.pink
            and outfit in (self.pink, self.white)
            and describe(crops[i]) @ self.color[:-1] + self.color[-1] >= self.color_floor
        ]
        if not could_match:
            return
        vectors = normalized(Encoders.run(self.encoder, prepared[could_match]))
        scores = np.where(self.member_classes, vectors @ self.refs.T, -2.)
        for i, row in zip(could_match, scores):
            first = row[self.pink_index]
            second = np.partition(row, -2)[-2]
            if (row.argmax() == self.pink_index and first - row[self.white_index] >= self.pair_margin
                    and first + self.slope * (first - second) >= self.threshold):
                people[i].update(outfit_id=self.pink, outfit_status="matched", outfit_score=float(first))
                ranked[i] = self.pink
