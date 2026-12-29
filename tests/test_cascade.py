"""Regression checks for dual detection and per-person outfit routing."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision.cascade import (
    OutfitReviewer,
    ReviewedDetector,
    VisibilityCheck,
    unfamiliar,
)
from asoul_vision.pipeline import Pipeline
from asoul_vision.training.outfit.fit_review import balanced_ridge, choose_policy


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.left = (0, 0, 40, 100)
        self.right = (60, 0, 100, 100)
        self.far = (140, 0, 180, 100)

    def detector(self, primary, second, zoom):
        d = ReviewedDetector.__new__(ReviewedDetector)
        d.threshold = 0.5
        d.primary, d.check, d.zoom = Mock(), Mock(), Mock()
        d.primary.boxes.return_value = primary
        d.check.boxes.return_value = second
        d.zoom.boxes.return_value = zoom
        return d

    def test_reliable_frame_needs_no_second_pass(self):
        d = self.detector([(self.left, 0.50)], [], [])
        self.assertEqual(d.boxes(self.image), [(self.left, 0.50)])
        d.check.boxes.assert_not_called()
        d.zoom.boxes.assert_not_called()

    def test_explicit_confirmation_model_does_not_load_production_weights(self):
        primary = Mock(threshold=0.5, size=640)
        primary.model.get_providers.return_value = ["CPUExecutionProvider"]
        confirm = Mock(threshold=0.5, size=640)
        with patch("asoul_vision.cascade.PersonDetector") as factory:
            detector = ReviewedDetector(primary, confirm)
        factory.assert_not_called()
        self.assertIs(detector.check, confirm)
        self.assertEqual((primary.threshold, confirm.threshold), (0.2, 0.2))
        self.assertEqual((detector.zoom.size, detector.zoom.threshold), (960, 0.5))
        self.assertIs(detector.zoom.model, primary.model)

    def test_cuda_zoom_loads_once_only_when_needed(self):
        primary = Mock(threshold=0.5, size=640)
        primary.model.get_providers.return_value = ["CUDAExecutionProvider"]
        primary.boxes = Mock(return_value=[(self.left, 0.8)])
        confirm = Mock()
        confirm.boxes.return_value = [(self.left, 0.8)]
        with patch("asoul_vision.cascade.session") as load:
            detector = ReviewedDetector(primary, confirm)
            detector.boxes(self.image)
            load.assert_not_called()
            primary.boxes.return_value = []
            detector.zoom.boxes = Mock(return_value=[(self.left, 0.9)])
            for _ in range(2):
                self.assertEqual(detector.boxes(self.image), [(self.left, 0.8)])
            load.assert_called_once_with(primary.model_name)
            self.assertIs(detector.zoom.model, load.return_value)
            self.assertIsNot(primary.model, detector.zoom.model)

    def test_recover_only_a_verified_weak_box_and_a_distinct_addition(self):
        d = self.detector(
            [(self.left, 0.9), (self.right, 0.22), (self.far, 0.21)],
            [((61, 1, 100, 99), 0.8), (self.far, 0.29)],
            [((4, 0, 29, 38), 0.87), (self.right, 0.8), (self.far, 0.72)],
        )
        result, weak = d.boxes_with_weak(self.image)
        self.assertEqual(result, [(self.left, 0.9), (self.right, 0.22), (self.far, 0.72)])
        self.assertEqual(weak, [])

    def test_unverified_box_can_only_continue_a_track(self):
        d = self.detector([(self.left, 0.45)], [(self.right, 0.75)], [])
        self.assertEqual(d.boxes_with_weak(self.image), ([], [(self.left, 0.45)]))
        self.assertEqual(d.boxes(self.image), [])
        d = self.detector([(self.left, 0.25)], [(self.left, 0.3)], [(self.far, 0.6)])
        self.assertEqual(d.boxes(self.image), [])

    def test_nested_zoom_detection_is_not_a_second_person(self):
        nested = (2, 4, 38, 40)
        for second in (0.25, 0.8):
            d = self.detector([(self.left, 0.9), (nested, 0.25)], [(nested, second)], [(nested, 0.8)])
            self.assertEqual(d.boxes_with_weak(self.image), ([(self.left, 0.9)], []))

    def test_blank_primary_needs_both_secondary_and_zoom(self):
        d = self.detector([], [(self.left, 0.79), (self.right, 0.52)], [(self.right, 0.63)])
        self.assertEqual(d.boxes(self.image), [(self.right, 0.52)])
        d = self.detector([], [(self.left, 0.30)], [(self.left, 0.89)])
        self.assertEqual(d.boxes(self.image), [])
        d.zoom.boxes.assert_not_called()

    def test_group_supplement_excludes_weak_and_nested_people(self):
        nested = (1, 1, 40, 26)
        d = self.detector([], [(nested, 0.8), (self.right, 0.28), (self.far, 0.7)], [])
        self.assertEqual(d.additional_people(self.image, [(self.left, 0.6)]), [(self.far, 0.7)])

    def test_low_light_proposal_needs_a_confident_aligned_second_view(self):
        image = np.full((360, 640, 3), 24, np.uint8)
        bright = image + 100
        person, shadow = (60, 0, 270, 340), (460, 100, 610, 360)
        d = self.detector([(person, .9)], [], [])
        d.refine = True
        d.check.threshold = .20
        self.assertEqual(d.boxes_with_weak(bright)[0], [(person, .9)])
        d.check.boxes.assert_not_called()
        for candidate in [((140, 100, 290, 360), .4), ((0, 0, 160, 180), .9)]:
            d.check.boxes.side_effect = [[(shadow, .05)], [candidate]]
            self.assertEqual(d.boxes_with_weak(image), ([(person, .9)], []))
        d.check.boxes.side_effect = [[(shadow, .05)], [((140, 100, 290, 360), .8)]]
        self.assertEqual(d.boxes_with_weak(image), ([(person, .9), (shadow, .8)], []))
        self.assertTrue((image == 24).all())

    def complete_pipe(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.pairs = [["a", "one"], ["a", "two"]]
        pipe.outfits = {key: {"name": key} for key in ("one", "two")}
        pipe.side, pipe.threshold, pipe.gap_weight = 8, 6.0, 2.0
        pipe.joint = Mock()
        pipe.reviewer = review = OutfitReviewer.__new__(OutfitReviewer)
        review.net = Mock()
        review.side, review.threshold, review.gap_weight, review.defer_below = 8, 4.5, 1.0, 10.0
        review.specialist = expert = VisibilityCheck.__new__(VisibilityCheck)
        expert.net = Mock()
        expert.side, expert.threshold, expert.weight, expert.minimum = 8, 5.0, 1.0, 6.0
        expert.confusions = []
        expert.coef, expert.intercept = np.zeros(6), -1.0
        return pipe

    def test_named_unknown_respects_independent_catalog_support_and_colour_veto(self):
        pipe = self.complete_pipe()
        pipe.open_set = Mock(dual_style=True, low=5)
        pipe.open_set.decide.return_value = ("unknown", "a")
        pipe.open_set.check_catalog.return_value = True
        pipe.joint.run.return_value = [np.array([[4., 2.]]), np.zeros((1, 152)), np.zeros((1, 1536))]
        pipe.reviewer.net.run.return_value = [np.array([[4., -2.]])]
        (known,) = pipe.classify(self.image, [self.left])
        self.assertEqual(known["outfit_id"], "one")
        pipe.open_set.check_catalog.return_value = False
        (changed,) = pipe.classify(self.image, [self.left])
        self.assertEqual(changed["outfit_status"], "unknown")
        pipe.open_set.check_catalog.return_value = True
        pipe.reviewer.net.run.return_value = [np.array([[2., 3.]])]
        pipe.reviewer.specialist.net.run.return_value = [np.array([[1., 2.]])]
        (ambiguous,) = pipe.classify(self.image, [self.left], include_rank=True)
        self.assertEqual(ambiguous["outfit_status"], "rejected")
        self.assertNotIn("_joint_evidence", ambiguous)

    def test_visibility_only_checks_rejected_boxes_and_requires_agreement(self):
        pipe = self.complete_pipe()
        pipe.joint.run.return_value = [np.array([[2.0, 1.0], [1.0, 2.0], [2.0, 1.0], [4.0, 2.0]])]
        pipe.reviewer.net.run.return_value = [np.array([[4.0, 1.0], [3.0, 2.0], [2.0, 3.0], [3.0, 2.0]])]
        expert = pipe.reviewer.specialist
        expert.net.run.return_value = [np.array([[5.0, 1.0], [5.0, 1.0], [3.0, 2.0]])]
        results = pipe.classify(self.image, [self.left, self.right, self.far, self.left], include_rank=True)
        self.assertEqual(expert.net.run.call_args.args[1]["rgb"].shape, (3, 8, 8, 3))
        self.assertEqual([p["outfit_id"] for p in results], ["one", "one", None, "one"])
        self.assertEqual(
            [p["_joint_evidence"][2:] for p in results], [(4.5, 1.0), (6.0, 1.0), (4.5, 1.0), (6.0, 2.0)]
        )

    def test_repeated_confusion_blocks_both_local_and_temporal_rescue(self):
        pipe = self.complete_pipe()
        pipe.joint.run.return_value = [np.array([[4.0, 2.0]])]
        pipe.reviewer.net.run.return_value = [np.array([[3.0, 2.0]])]
        expert = pipe.reviewer.specialist
        expert.confusions = [(0, 1)]
        expert.net.run.return_value = [np.array([[9.0, 2.0]])]
        result = pipe.classify(self.image, [self.left], include_rank=True)[0]
        self.assertIsNone(result["outfit_id"])
        self.assertNotIn("_joint_evidence", result)
        self.assertNotIn("_ranked_outfit", result)

    def test_unfamiliar_high_score_is_reviewed_in_training_and_inference(self):
        pipe = self.complete_pipe()
        base = np.array([[8.0, 4.0]])
        large = np.array([[3.0, 2.0]])
        local = np.array([[5.0, 2.0]])
        pipe.joint.run.return_value = [base]
        pipe.reviewer.net.run.return_value = [large]
        expert = pipe.reviewer.specialist
        expert.intercept = 1.0
        expert.net.run.return_value = [local]
        out = pipe.classify(self.image, [self.left])[0]
        self.assertEqual(out["outfit_score"], 5.0)
        meta = [
            dict(gap_weight=2.0),
            dict(gap_weight=1.0, defer_below=10.0, threshold=4.5),
            dict(gap_weight=1.0, threshold=5.0),
        ]
        policy = choose_policy(
            [base, large, local],
            np.array([-1]),
            np.array([True]),
            meta,
            dict(coef=expert.coef, intercept=expert.intercept),
        )
        self.assertGreater(policy["minimum"], 8.0)

    def test_ridge_balances_rare_negatives_and_rejects_empty_classes(self):
        scores = np.array([[8.0, 1.0]] * 20 + [[1.0, 1.0]])
        labels = np.array([False] * 20 + [True])
        config = balanced_ridge(scores, labels)
        np.testing.assert_equal(unfamiliar(scores, **config), labels)
        with self.assertRaises(ValueError):
            balanced_ridge(scores, ~np.zeros(len(scores), dtype=bool))

    def test_catalog_order_must_match(self):
        with patch("asoul_vision.cascade.session") as session:
            session.return_value.get_modelmeta.return_value.custom_metadata_map = {
                "pairs": json.dumps([["a", "x"]])
            }
            with self.assertRaises(ValueError):
                OutfitReviewer([["a", "y"]])

    def test_review_is_per_person_and_keeps_its_own_evidence(self):
        pipe = self.complete_pipe()
        pipe.pairs = [["a", "one"], ["b", "two"]]
        pipe.joint.run.return_value = [np.array([[6.0, 3.0], [2.0, 1.0], [4.0, 2.0]], dtype=np.float32)]
        review = pipe.reviewer
        review.side = 12
        review.specialist.net.run.return_value = [np.array([[0.0, 0.0]])]
        review.net.run.return_value = [np.array([[1.0, 3.0], [2.0, 2.5]], dtype=np.float32)]
        boxes = [self.left, self.right, self.far]
        rich = pipe.classify(self.image, boxes, include_rank=True)
        self.assertEqual([r["outfit_id"] for r in rich], ["one", "two", None])
        self.assertEqual([r["_joint_evidence"][2:] for r in rich], [(6.0, 2.0), (4.5, 1.0), (4.5, 1.0)])
        self.assertEqual([r["box"] for r in rich], list(map(list, boxes)))
        self.assertEqual(review.net.run.call_args.args[1]["rgb"].shape, (2, 12, 12, 3))
        plain = pipe.classify(self.image, boxes)
        self.assertFalse(any(k.startswith("_") for item in plain for k in item))
        self.assertEqual(pipe.classify(self.image, []), [])
        self.assertIsNone(plain[-1]["member"])

    def test_no_review_when_all_strong(self):
        review = self.complete_pipe().reviewer
        scores = np.array([[8.0, 7.0]])
        logits, t, w = review.review(self.image, [self.left], None, scores, 6.0, 2.0)
        review.net.run.assert_not_called()
        np.testing.assert_equal(logits, scores)
        np.testing.assert_equal(t, [6.0])
        np.testing.assert_equal(w, [2.0])


if __name__ == "__main__":
    unittest.main()
