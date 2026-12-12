import unittest

import numpy as np

from asoul_vision.pair_rescue import catalog_confidence
from asoul_vision.training.outfit.calibrate import choose_threshold, detected_labels
from asoul_vision.training.outfit.data import background_box


class OutfitCalibrationTests(unittest.TestCase):
    def test_one_person_matches_only_one_candidate(self):
        people = [dict(box=[0, 0, 100, 100], member="bella", outfit_id="pink")]
        boxes = [[0, 0, 100, 100], [2, 2, 96, 95], [10, 20, 30, 40]]
        np.testing.assert_array_equal(detected_labels(boxes, people, {("bella", "pink"): 0}), [0, -1, -1])

    def test_background_budget_is_separate_and_threshold_respects_ties(self):
        scores = np.array([[8, 0], [7, 0], [6, 0], [6, 0], [5, 0]], dtype=np.float32)
        labels = np.array([0, -1, 0, -1, 0])
        background = np.array([False, True, False, False, False])
        for rate in (0, 1):
            result = choose_threshold(scores, labels, background, 3, 0, rate)
            accepted = catalog_confidence(scores, result["gap_weight"]) >= result["threshold"]
            self.assertFalse(accepted[2] or accepted[3])
            self.assertEqual(int((accepted & background).sum()), result["background_accepted"])
            self.assertEqual(int((accepted & ~background).sum()), result["correct"])
            self.assertEqual(result["wrong"], 0)

    def test_background_tile_requires_empty_space(self):
        row = dict(id="0" * 64, width=100, height=60, people=[{"box": [0, 0, 100, 60]}])
        self.assertIsNone(background_box(row))
        row["people"] = []
        self.assertEqual(background_box(row), (0, 0, 14, 20))
