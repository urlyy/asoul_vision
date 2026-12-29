"""Open-set safety gates and recording review contracts, without model downloads."""

import base64
import importlib
import json
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision.catalog import MEMBERS
from asoul_vision.cascade import ReviewedDetector
from asoul_vision.open_set import OpenSet, palette


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((192, 192, 3), [230, 15, 10], dtype=np.uint8)
        self.head = np.array([0.9, 0.1, 0, 0, 0, 0, 1, 0.8] + [1] * 144, dtype="f")
        reference = palette(self.crop, self.head[8:])
        config = dict(members=list(MEMBERS), counts=[1], low=4, borderline=6, colour_min=0.8,
                      profile_min=-3, profile=[[0], [1], [[1]], [1], [1]])
        self.policy = OpenSet(dict(open_set=json.dumps(config),
                              palettes=base64.b64encode((reference * 255).astype("uint8"))), [["bella", "coat"]])

    def decide(self, score=3, width=200, height=400):
        return self.policy.decide(self.head, self.crop, (0, 0, width, height), 0, np.array([score]), "bella")

    def test_unknown_needs_positive_member_and_clear_outfit(self):
        self.assertEqual(self.decide(), ("unknown", "bella"))
        self.assertEqual(self.decide(width=50), ("rejected", None))
        self.assertEqual(self.decide(height=80), ("rejected", None))
        self.assertIsNone(self.decide(10, 50, 80))
        self.head[1] = 0.88
        self.assertEqual(self.decide(), ("rejected", None))
        self.head[1] = 0
        self.head[6] = 0.42
        self.assertEqual(self.decide(), ("rejected", None))
        self.head[6] = 1
        self.head[5] = 0.85
        self.assertEqual(self.decide(11), ("rejected", None))

    def test_recolour_can_overrule_a_strong_known_prediction(self):
        self.assertIsNone(self.decide(11))
        self.crop[:] = [10, 230, 15]
        self.assertEqual(self.decide(11), ("unknown", "bella"))
        self.head[6] = np.nan
        with self.assertRaises(ValueError):
            self.decide(11)

    def test_partial_view_can_keep_supported_known_but_not_unknown(self):
        self.head[6] = 0.32
        args = self.head, self.crop, (0, 0, 180, 220), 0, np.array([3]), "bella"
        self.assertIsNone(self.policy.decide(*args, final_score=8))
        self.assertEqual(self.policy.decide(*args, final_score=3), ("rejected", None))
        self.head[6] = 0.05
        self.assertEqual(self.policy.decide(*args, final_score=8), ("rejected", None))

    def test_conflicting_known_member_is_not_displayed(self):
        self.head[:5] = [0.2, 0.46, 0, 0, 0]
        self.assertEqual(self.decide(9), ("rejected", None))
        self.head[:5] = [0.05, 0.9, 0, 0, 0]
        self.assertEqual(self.decide(5), ("rejected", None))
        self.assertEqual(self.decide(3), ("unknown", "diana"))

    def test_joint_head_needs_local_colour_and_clear_identity(self):
        self.policy.joint_members = list(MEMBERS)
        head = np.r_[self.head, [8, 0, 0, 0, 0, 6, 4]]
        box = (0, 0, 160, 300)
        def predict():
            return self.policy.decide(head, self.crop, box, 0, np.array([11]), "bella")

        self.assertIsNone(predict())
        self.crop[:] = [10, 230, 15]
        self.assertEqual(predict(), ("unknown", "bella"))
        head[5] = 0.25
        self.assertEqual(predict(), ("rejected", None))
        head[5] = 0
        head[-1] = -4
        self.assertIsNone(predict())
        head[-1] = 4
        head[-2] = 0
        self.assertEqual(predict(), ("rejected", None))
        self.crop[::4] = 0
        self.assertIsNone(predict())
        head[-2] = 6
        box = (0, 0, 79, 260)
        self.assertIsNone(predict())
        with self.assertRaises(ValueError):
            self.decide(10)

    def test_style_references_respect_identity_and_framing(self):
        self.policy.joint_members = list(MEMBERS)
        self.policy.style_reference = np.zeros((1, 74), dtype="f")
        self.policy.style_reference[:, 1] = 0.1
        head = np.r_[self.head, [8, 0, 0, 0, 0, 6, 1]]
        self.crop[:] = [10, 230, 15]

        def predict(width=160):
            return self.policy.decide(head, self.crop, (0, 0, width, 300), 0, np.array([11]), "bella")

        self.assertEqual(predict(), ("unknown", "bella"))
        self.assertEqual(predict(79), ("rejected", None))
        head[5] = 0.2
        self.assertNotEqual(predict(), ("unknown", "bella"))
        head[5] = 0
        head[6] = 0.45
        self.assertNotEqual(predict(), ("unknown", "bella"))
        head[6] = 1
        head[:2] = [0.55, 0.45]
        self.assertNotEqual(predict(), ("unknown", "bella"))
        head[:2] = [0.9, 0.1]
        self.policy.style_reference[:, 2:] = 1
        self.assertIsNone(predict())

    def test_rare_relative_score_requires_unusual_pattern_and_no_review_rescue(self):
        self.policy.joint_members = list(MEMBERS)
        self.policy.style_reference = np.zeros((1, 74), dtype="f")
        self.policy.style_reference[0, :2] = [0.8, 0.1]
        head = np.r_[self.head, [8, 0, 0, 0, 0, 6, -2]]
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([11]), "bella"
        self.assertIsNone(self.policy.decide(*args))
        self.policy.profile[3][0] = 3.5
        self.assertEqual(self.policy.decide(*args), ("unknown", "bella"))
        self.assertIsNone(self.policy.decide(*args, final_score=14))

    def dual_head(self):
        self.policy.joint_members = list(MEMBERS)
        self.policy.style_reference = np.zeros((1, 74), dtype="f")
        self.policy.style_reference[:, 1] = 0.1
        self.policy.dual_style = "v1"
        return np.r_[self.head, [8, 0, 0, 0, 0, 6, -1, 9, 0, 0]]

    def test_dual_colour_preserves_identity_and_size_gates(self):
        head = self.dual_head()
        def predict(width=160):
            return self.policy.decide(head, self.crop, (0, 0, width, 300), 0, np.array([11]), "bella")

        self.assertEqual(predict(), ("unknown", "bella"))
        self.assertEqual(predict(79), ("rejected", None))
        head[5] = 0.25
        self.assertNotEqual(predict(), ("unknown", "bella"))
        head[5] = 0.0
        head[157] = 1
        self.assertEqual(predict(), ("rejected", None))
        with self.assertRaises(ValueError):
            self.policy.decide(head[:159], self.crop, (0, 0, 160, 300), 0, np.array([11]), "bella")

    def test_dual_structure_protects_only_a_reviewed_known_style(self):
        head = self.dual_head()
        head[159] = -3
        self.policy.profile[3][0] = 4.5
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([6.5]), "bella"
        self.assertEqual(self.policy.decide(*args), ("unknown", "bella"))
        self.assertIsNone(self.policy.decide(*args, final_score=7))
        head[160] = -3
        self.assertEqual(self.policy.decide(*args, final_score=7), ("unknown", "bella"))

    def test_dual_structure_mismatch_also_needs_colour_evidence(self):
        head = self.dual_head()
        head[159:] = [-3, -3, -2]
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([7]), "bella"
        self.assertIsNone(self.policy.decide(*args))
        self.crop[:] = [10, 230, 15]
        self.assertEqual(self.policy.decide(*args), ("unknown", "bella"))
        self.assertIsNone(self.policy.decide(*args, final_score=10))

    def portrait_case(self):
        head = np.r_[self.dual_head(), np.tile([0.8, 0.05, 0.05, 0.05, 0.05], 3)]
        self.policy.portrait_check = "v1"
        head[159] = -3
        evidence = np.stack([head.copy() for _ in range(3)])
        head[:2] = [0.47, 0.29]
        return head, Mock(return_value=evidence)

    def test_portrait_check_requires_all_three_votes_and_a_clear_view(self):
        head, review = self.portrait_case()
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([2]), "bella"
        rejected = ("rejected", None)
        self.assertEqual(self.policy.decide(*args), rejected)
        self.assertEqual(self.policy.decide(*args, review=review), ("unknown", "bella"))
        self.assertEqual(review.call_args.args[0].shape, (3, 192, 192, 3))
        for row, start in [(head, 162), (review.return_value[0], 167), (review.return_value[1], 172)]:
            old = row[start:start + 2].copy()
            row[start:start + 2] = [0.05, 0.85]
            self.assertEqual(self.policy.decide(*args, review=review), rejected)
            row[start:start + 2] = old
        review.return_value[:, 5] = 0.20
        self.assertEqual(self.policy.decide(*args, review=review), rejected)
        review.return_value[:, 5] = np.nan
        with self.assertRaises(ValueError):
            self.policy.decide(*args, review=review)

    def test_portrait_check_skips_known_tiny_unclear_and_non_targets(self):
        head, review = self.portrait_case()

        def predict(width=160, score=2):
            return self.policy.decide(
                head, self.crop, (0, 0, width, 300), 0, np.array([score]), "bella", review=review,
            )

        self.assertIsNone(predict(score=12))
        self.assertEqual(predict(79), ("rejected", None))
        for index, value in [(157, 1), (6, 0.45), (5, 0.6)]:
            original = head[index]
            head[index] = value
            self.assertEqual(predict(), ("rejected", None))
            head[index] = original
        review.assert_not_called()

    def test_borderline_non_target_needs_a_strong_original_and_clear_second_view(self):
        head, review = self.portrait_case()
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([2]), "bella"
        head[5] = 0.20
        self.assertEqual(self.policy.decide(*args, review=review), ("rejected", None))
        review.assert_not_called()
        head[:2] = [0.72, 0.10]
        self.assertEqual(self.policy.decide(*args, review=review), ("unknown", "bella"))
        review.return_value[:, 5] = 0.18
        self.assertEqual(self.policy.decide(*args, review=review), ("rejected", None))
        head[5] = 0.26
        review.reset_mock()
        self.assertEqual(self.policy.decide(*args, review=review), ("rejected", None))
        review.assert_not_called()

    def test_cross_member_conflict_needs_both_independent_confirmations(self):
        head, review = self.portrait_case()
        head[:2] = [0.54, 0.32]
        head[152:154] = [0, 8]
        args = head, self.crop, (0, 0, 160, 300), 0, np.array([10]), "diana"
        self.assertIsNone(self.policy.decide(*args))
        self.assertEqual(self.policy.decide(*args, review=review), ("unknown", "bella"))
        review.return_value[2, 157] = 1
        self.assertIsNone(self.policy.decide(*args, review=review))


class ProposalTests(unittest.TestCase):
    def test_average_only_unique_non_competing_boxes(self):
        original = ((0, 0, 100, 180), .6)
        reference = ((30, 0, 130, 180), .72)
        align = ReviewedDetector._align
        self.assertEqual(align([original], [reference]), [((15, 0, 115, 180), .6)])
        pair = [original, ((60, 0, 160, 180), .8)]
        self.assertEqual(align(pair, [reference]), pair)
        self.assertEqual(align([original], [reference, reference]), [original])

    def test_still_group_addition_needs_zoom_confirmation(self):
        det = ReviewedDetector.__new__(ReviewedDetector)
        det.refine = True
        existing = [((0, 0, 90, 180), .9), ((120, 0, 220, 180), .8)]
        extra = ((260, 0, 360, 180), .9)
        det.boxes_with_weak = Mock(side_effect=lambda image: (existing.copy(), []))
        det.additional_people = Mock(return_value=[extra])
        det._zoom_boxes = Mock(side_effect=[[], [extra]])
        self.assertEqual(det.boxes(None), existing)
        self.assertEqual(det.boxes(None), existing + [extra])


class RecordingTests(unittest.TestCase):
    def test_only_unknown_pending_can_be_deferred_and_the_whole_bv_waits(self):
        folder = Path(__file__).resolve().parents[1] / ".agents/skills/recording-update/scripts"
        with patch.dict(sys.modules), patch.object(sys, "path", [str(folder), *sys.path]):
            cli = importlib.import_module("cli")
            row = dict(bvid="BV123", cards=[dict(id="known"), dict(id="unknown-bella-0", unknown=True)])
            options = SimpleNamespace(apply=True, defer_unknown=True)
            flags = {"BV123/known": dict(status=1)}
            with (
                patch.object(cli, "jobs", return_value=[row]),
                patch.object(cli, "result", return_value=Path(__file__)),
                patch.object(cli, "STATE", Path(__file__)),
                patch.object(cli, "read", side_effect=[flags, row, {}, row, flags, row]),
                patch.object(cli, "positions") as positions,
                patch("builtins.print"),
            ):
                cli.merge(options)
                with self.assertRaises(SystemExit):
                    cli.merge(options)
                options.defer_unknown = False
                with self.assertRaises(SystemExit):
                    cli.merge(options)
                positions.assert_not_called()

    def test_recording_requires_independent_hits_in_the_same_part_and_time_window(self):
        folder = Path(__file__).resolve().parents[1] / ".agents/skills/recording-update/scripts"
        with patch.dict(sys.modules), patch.object(sys, "path", [str(folder), *sys.path]):
            scan = importlib.import_module("recognize")

            def shot(second, view, page=1):
                visual = np.ones(768, np.int8)
                visual[40 * view:40 * (view + 1)] = -1
                person = dict(signature=[1] * 78, appearance=base64.b64encode(visual.tobytes()).decode())
                return second, page, second, person

            a, b, c = shot(0, 0), shot(10, 1), shot(20, 2)
            for sequence in ([a], [a, b], [a, b, shot(15, 0)], [a, b, shot(20, 2, 2)],
                             [a, b, shot(25, 2)], [a, b, shot(10, 2)]):
                self.assertFalse(scan.grouped_hits({"unknown-bella": sequence}))
            self.assertEqual(scan.confirmed_views([a, b, c, shot(120, 0)], 5), [a, b, c])
            self.assertEqual(len(scan.confirmed_views([a, b, shot(40, 2)], 10)), 3)
            self.assertEqual(scan.grouped_hits({"coat": [a]}), {"coat": [a]})
            for i, row in enumerate([a, b, c]):
                pixels = np.full((10, 6, 3), 100 + i * 4, np.uint8)
                row[3]["view"] = base64.b64encode(pixels.tobytes()).decode()
            self.assertFalse(scan.confirmed_views([a, b, c], 5))
            for i, row in enumerate([a, b, c]):
                pixels = np.full((10, 6, 3), 100, np.uint8)
                pixels[:, i * 2:i * 2 + 2] = 220
                row[3]["view"] = base64.b64encode(pixels.tobytes()).decode()
            self.assertEqual(scan.confirmed_views([a, b, c], 5), [a, b, c])

            # An intermediate outlier must not hide a valid later combination.
            shots = [shot(i * 5, i) for i in range(4)]
            for row, angle in zip(shots, [0, 48, -58, -69], strict=True):
                x = np.deg2rad(angle)
                vector = np.tile([np.cos(x), np.sin(x)], 384)
                raw = np.rint(127 * vector / abs(vector).max()).astype("int8")
                row[3]["appearance"] = base64.b64encode(raw.tobytes()).decode()
            self.assertEqual(scan.confirmed_views(shots, 5), [shots[i] for i in [0, 2, 3]])

    def test_member_and_visual_grouping_survive_resume_and_only_confirmed_ids_export(self):
        folder = Path(__file__).resolve().parents[1] / ".agents/skills/recording-update/scripts"
        with patch.dict(sys.modules), patch.object(sys, "path", [str(folder), *sys.path]):
            scan = importlib.import_module("recognize")
            cli = importlib.import_module("cli")
            hits = {}
            for i, colour in enumerate([[230, 10, 10]] * 3 + [[10, 230, 10]] * 3):
                pixels = np.full((96, 64, 3), colour, dtype="uint8")
                box = [0, 0, 64, 96]
                visual = np.ones(768, np.int8)
                visual[40 * i:40 * (i + 1)] = -1
                person = dict(outfit_status="unknown", member="bella", outfit_id=None,
                              outfit=None, box=box, signature=scan.signature(pixels, box),
                              appearance=base64.b64encode(visual.tobytes()).decode())
                people = [person, dict(person, member="diana"), dict(person, member=None)]
                row = dict(second=i * 5, page=1, part_second=i * 5, people=people)
                scan.remember(hits, json.loads(json.dumps(row)))
            hits = scan.grouped_hits(hits)
            self.assertEqual(sorted(map(len, hits.values())), [3, 3, 3, 3])
            self.assertEqual(sum(k.startswith("unknown-bella-") for k in hits), 2)
            key = next(iter(hits))
            frame = dict(page=1, part_second=0, image="shot.jpg")
            sample = dict(bvid="BV1234567890", parts=[dict(page=1, duration=300)],
                          cards=[dict(id=key, frames=[frame])])
            flag = dict(id=key, first=0, image=frame["image"], position=[1, 0], status=1)
            self.assertEqual(cli.positions([sample], {}), {})
            with self.assertRaises(ValueError):
                cli.positions([sample], {sample["bvid"] + "/" + key: flag})
            oid = next(iter(cli.read(cli.ROOT / "catalog/outfits.json")))
            sample["cards"].append(dict(id=oid, frames=[dict(frame, part_second=10)]))
            flags = {sample["bvid"] + "/" + key: dict(flag, id=oid),
                     sample["bvid"] + "/" + oid: dict(flag, id=oid, position=[1, 10])}
            self.assertEqual(cli.positions([sample], flags), {sample["bvid"]: {oid: [1, 0]}})
