"""Rehearsal and gated detector checks, without needing weights or a GPU."""

import unittest
from collections import Counter, defaultdict
from unittest.mock import Mock

import numpy as np

from asoul_vision.training.person.crowds import crowd_order, crowd_scene
from asoul_vision.training.person.evaluate_crowds import (
    count_frame,
    predict,
    recover,
    verified,
)


class CrowdTrainingTests(unittest.TestCase):
    def test_replay_small_people_and_keep_every_group_once(self):
        def row(*heights):
            return {"height": 100, "people": [{"box": [0, 0, 30, h]} for h in heights]}

        rows = [row(61), row(51, 75), row(90, 50, 90)]
        order = crowd_order(rows, 1)
        self.assertEqual(order.count((1, "full")), 1)
        self.assertEqual(order.count((2, "full")), 2)
        self.assertIn((0, "crowd"), order)
        with self.assertRaises(ValueError):
            crowd_order(rows[:2], 1)

    def test_compositing_uses_tight_silhouettes_and_keeps_background(self):
        stage = np.zeros((360, 640, 3), np.uint8)
        rgba = np.full((14, 4, 4), 255, np.uint8)
        rgba[:, 0, 3] = 0
        image, boxes = crowd_scene(stage, [rgba], np.random.default_rng(331))
        self.assertEqual(image.shape, (384, 640, 3))
        self.assertFalse(stage.any())
        self.assertGreaterEqual(len(boxes), 3)
        for left, top, right, bottom in boxes.astype(int):
            inside = image[top:bottom, left:right, 0] >= 128
            for edge in (inside[0], inside[-1], inside[:, 0], inside[:, -1]):
                self.assertTrue(edge.any())


class CrowdEvaluationTests(unittest.TestCase):
    def test_secondary_confirmation_never_replaces_primary_box(self):
        box = (0, 0, 30, 60)
        confirmation = [((3, 3, 33, 63), 0.5)]
        self.assertEqual(verified([(box, 0.2)], confirmation), [(box, 0.2)])
        self.assertEqual(verified([(box, 0.19)], confirmation), [])
        self.assertEqual(verified([(box, 0.2)], [(box, 0.49)]), [])

    def test_extra_views_can_only_append_distinct_boxes(self):
        original = [((0, 0, 100, 200), 0.95)]
        new = ((120, 0, 170, 70), 0.5)
        self.assertEqual(
            recover(original, [((35, 60, 61, 90), 0.91), ((8, 1, 104, 200), 0.87), new, new]),
            original + [new],
        )
        self.assertEqual(len(original), 1)

    def test_avoid_extra_pass_on_empty_or_settled_frames(self):
        primary, secondary, enlarged = Mock(), Mock(), Mock()
        box = (0, 0, 100, 100)
        primary.boxes.side_effect = [[(box, 0.5)], []]
        for expected in ([(box, 0.5)], []):
            results, checked, revisit = predict(None, primary, secondary, enlarged, None)
            self.assertFalse(checked)
            self.assertFalse(revisit)
            self.assertEqual(results["enlarged"], expected)
        secondary.boxes.assert_not_called()
        enlarged.boxes.assert_not_called()

    def test_recovery_requires_three_views_of_same_person(self):
        primary, secondary, enlarged = Mock(), Mock(), Mock()
        anchor = (0, 0, 100, 100)
        other = (300, 0, 400, 100)
        primary.boxes.return_value = [(anchor, 0.2)]
        secondary.boxes.side_effect = [[(other, 0.3)], [(anchor, 0.2)]]
        enlarged.boxes.return_value = [(other, 0.81), (anchor, 0.78)]
        for expected in ([], [(anchor, 0.78)]):
            results, checked, revisit = predict(None, primary, secondary, enlarged, None)
            self.assertTrue(checked)
            self.assertEqual(revisit, bool(expected))
            self.assertEqual(results["verified"], [])
            self.assertEqual(results["enlarged"], expected)
        enlarged.boxes.assert_called_once()

    def test_small_group_recall_and_duplicate_count_are_separate(self):
        totals = defaultdict(Counter)
        row = {
            "height": 100,
            "people": [{"box": (0, 0, 30, 50)}, {"box": (40, 0, 60, 80)}, {"box": (70, 0, 90, 20)}],
        }
        count_frame(totals, row, {"run": [((0, 0, 30, 50), 0.99), ((0, 0, 20, 40), 0.75)]})
        self.assertEqual(totals["run"]["small_group_truth"], 2)
        self.assertEqual(totals["run"]["small_group_found"], 1)
        self.assertEqual(totals["run"]["duplicates"], 1)
        self.assertEqual(totals["run"]["unmatched"], 1)
