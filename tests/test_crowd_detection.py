"""Rehearsal and gated detector checks, without needing weights or a GPU."""

import unittest
from unittest.mock import Mock

import numpy as np

from asoul_vision.cascade import ReviewedDetector
from asoul_vision.training.person.compare import compare
from asoul_vision.training.person.crowds import crowd_order, crowd_scene
from asoul_vision.training.person.evaluate import evaluate, summarize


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
    def test_cascade_results_are_scored_without_a_second_threshold(self):
        box = (0, 0, 30, 90)
        row = dict(id="sample", width=100, height=100, people=[dict(box=box)])
        data = Mock(rows={"sample": row}, plan={"test_pose_frames": [], "test_camera_closeups": []})
        data.full_frames.return_value = [row]
        data.scene.return_value = (None, np.asarray([box]))
        primary, confirm = Mock(threshold=0.5), Mock()
        primary.model.get_providers.return_value = ["CPUExecutionProvider"]
        primary.boxes.return_value = [(box, 0.23)]
        confirm.boxes.return_value = [(box, 0.8)]
        records = {}
        metrics = evaluate(ReviewedDetector(primary, confirm), data, "test", predictions=records)
        self.assertEqual(metrics["full"]["found"], 1)
        self.assertEqual(records["sample"]["full"], [(box, 0.23)])
        slices, _ = compare(data, {"sample": {"full": []}}, records, "test")
        self.assertEqual(slices["full"]["candidate_only"], 1)

    def test_extra_crops_have_separate_totals(self):
        box = (5, 5, 45, 155)
        row = dict(id="abcdef", width=200, height=200, people=[dict(box=box)])
        data = Mock(rows={"abcdef": row}, plan={"test_pose_frames": [], "test_camera_closeups": []})
        data.full_frames.return_value = [row]
        data.scene.return_value = (None, np.asarray([box]))
        detector = Mock()
        detector.boxes.return_value = [(box, 0.9)]
        records = {}
        metrics = evaluate(detector, data, "test", predictions=records, extra_scenes=True)
        slices, _ = compare(data, records, records, "test")
        for key in ("full", "half_camera", "upper22", "upper32"):
            self.assertEqual(metrics[key]["truth"], 1)
            self.assertEqual(slices[key]["both"], 1)

    def test_small_group_recall_and_duplicate_count_are_separate(self):
        row = {
            "height": 100,
            "people": [{"box": (0, 0, 30, 50)}, {"box": (40, 0, 60, 80)}, {"box": (70, 0, 90, 20)}],
        }
        data = Mock(rows={"sample": row}, plan={"test_camera_closeups": []})
        records = {"sample": {"full": [((0, 0, 30, 50), 0.99), ((0, 0, 20, 40), 0.75)]}}
        counts = summarize(data, records)["full"]
        self.assertEqual(counts["multi_truth"], 3)
        self.assertEqual(counts["multi_found"], 1)
        self.assertEqual(counts["small_group_truth"], 2)
        self.assertEqual(counts["small_group_found"], 1)
        self.assertEqual(counts["duplicates"], 1)
        self.assertEqual(counts["unmatched"], 1)
