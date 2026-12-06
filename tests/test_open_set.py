from concurrent.futures import Future
import unittest
from unittest.mock import Mock, patch
import numpy as np
from src.live import Live
from src.neural import NeuralOutfits
from src.outfit_specialist import BirthdaySpecialist, WeddingSpecialist
from src.pipeline import Pipeline
from src.recognition import accept_outfits
from src.temporal import OutfitHistory
from src.tracking import Tracks


class OpenSetTests(unittest.TestCase):
    def test_birthday_confirmation_requires_the_first_rank_and_local_evidence(self):
        specialist = BirthdaySpecialist(dict(neural_birthday_label="purple", neural_birthday_weights=np.ones(1),
                                             neural_birthday_bias=0., neural_birthday_floor=.6,
                                             neural_birthday_margin=.08))
        with patch("src.outfit_specialist.describe_birthday", side_effect=[np.array([.04]), np.array([.23])]) as describe:
            self.assertFalse(specialist.confirms("unrelated", .81, None))
            self.assertFalse(specialist.confirms("purple", .59, None))
            describe.assert_not_called()
            self.assertFalse(specialist.confirms("purple", .68, None))
            self.assertTrue(specialist.confirms("purple", .68, None))

    def test_neural_fast_path_sends_only_unresolved_crops_to_vit(self):
        model = dict(
            neural_mix=.5, neural_mobile_onnx=np.zeros(1, dtype="u1"),
            neural_vit_onnx=np.zeros(1, dtype="u1"), neural_labels=np.array(["common", "variant"]),
            neural_members=np.array(["bella", "bella"]), neural_mobile_refs=np.eye(2),
            neural_vit_refs=np.eye(2), neural_threshold=.95, neural_gap_weight=0.,
            neural_pair_labels=np.array(["common", "variant"]), neural_pair_weights=np.zeros(1),
            neural_pair_bias=0., neural_pair_margin=.1, neural_pair_relaxation=0., neural_pair_family_gap=0.,
            neural_fast_floor=.93, neural_fast_gap=.26, neural_fast_excluded=np.array(["variant"]),
        )
        with patch("src.neural.session", side_effect=["mobile", "vit"]):
            outfits = NeuralOutfits(model)
        image = np.zeros((16, 16, 3), dtype="u1")
        classifier = np.array([[1., 0.], [0., 1.], [.75, .66]])
        with patch.object(outfits, "_refine"), \
                patch("src.neural.Encoders.run", side_effect=[classifier, np.array([[0., 1.], [.5, .5]])]) as run:
            people = outfits.classify([image] * 3, np.array(["bella"] * 3), np.ones(3))
        self.assertEqual(run.call_args.args[0], "vit")
        self.assertEqual(len(run.call_args.args[1]), 2)
        self.assertEqual([row["outfit_id"] for row in people], ["common", "variant", None])

    def test_wedding_model_runs_only_for_a_verified_member_and_supported_pair(self):
        classes = np.array(["pink", "white", "other"])
        owners = np.array(["bella", "bella", "gladys"])
        snapshot = dict(
            neural_wedding_onnx=np.zeros(1, dtype="u1"),
            neural_wedding_refs=np.array([[1., 0.], [.2, .98], [0., 1.]]),
            neural_wedding_labels=np.array(["pink", "white"]),
            neural_wedding_color=np.array([1., 0.]), neural_wedding_color_floor=.65,
            neural_wedding_pair_margin=.14, neural_wedding_threshold=.8, neural_wedding_gap_weight=0.,
        )
        specialist = WeddingSpecialist(snapshot, classes, owners, gpu=False)
        specialist.encoder = object()
        people = [dict(member="bella", outfit_id=None, outfit_status="unknown"),
                  dict(member="bella", outfit_id=None, outfit_status="unknown"),
                  dict(member="gladys", outfit_id="other", outfit_status="matched")]
        ranked = ["white", "pink", "white"]
        crops = np.zeros((3, 2, 2, 3), dtype="u1")
        with patch("src.outfit_specialist.describe", side_effect=[np.array([.8]), np.array([.1])]), \
                patch("src.outfit_specialist.Encoders.run", return_value=np.array([[1., 0.]])) as run:
            specialist.confirm(people, ranked, crops, np.arange(6).reshape(3, 2))
        np.testing.assert_array_equal(run.call_args.args[1], [[0, 1]])
        self.assertEqual([person["outfit_id"] for person in people], ["pink", None, "other"])
        self.assertEqual(ranked, ["pink", "pink", "white"])

    def test_stranger_skips_outfit_encoder_and_known_member_has_unknown_outfit(self):
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.encoders = Mock()
        pipeline.encoders.identify.return_value = np.array([[1., 0.], [0., 1.]])
        pipeline.encoders.describe.return_value = np.array([[0., 1.]])
        pipeline.outfits = {"zv-0001": {"name": "测试衣服"}}
        pipeline.detector = Mock()
        pipeline.detector.boxes.return_value = [((0, 0, 8, 8), .9), ((8, 0, 16, 8), .8)]
        pipeline.model = dict(
            identity_coef=np.ones((3, 1)), members=np.array(["bella"]),
            member_refs=np.array([[1., 0.]]), member_ref_owner=np.array([0]),
            member_threshold=.76,
            projection=np.eye(2), refs=np.array([[1., 0.]]),
            ref_labels=np.array(["zv-0001"]), ref_members=np.array(["bella"]),
            threshold=.8, margin=0.,
        )
        people = pipeline.predict(np.zeros((8, 16, 3), dtype=np.uint8))
        self.assertEqual([person["member"] for person in people], ["bella"])
        self.assertEqual(people[0]["outfit_status"], "unknown")
        self.assertIsNone(people[0]["outfit"])
        self.assertEqual(len(pipeline.encoders.describe.call_args.args[0]), 1)

    def test_palette_fallback_only_fills_unresolved_outfits_with_its_own_labels(self):
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.encoders = Mock()
        pipeline.encoders.identify.return_value = np.repeat([[1., 0.]], 3, axis=0)
        pipeline.encoders.describe.return_value = np.repeat([[1., 0.]], 3, axis=0)
        pipeline.neural = Mock()
        pipeline.neural.classify.return_value = [dict(member="bella", outfit_id=label)
                                                  for label in (None, "neural", None)]
        pipeline.palette_fallback = {"extra"}
        pipeline.outfits = {"neural": {"name": "新衣服"}, "extra": {"name": "已收录"}}
        pipeline.model = dict(identity_coef=np.ones((3, 1)), members=np.array(["bella"]),
                              member_refs=np.array([[1., 0.]]), member_ref_owner=np.array([0]), member_threshold=.8)
        with patch("src.pipeline.describe_palette", return_value=np.ones(2)), \
                patch("src.pipeline.recognize_outfits", return_value=[
                    dict(member="bella", outfit_id="extra", _ranked_outfit="extra"),
                    dict(member="bella", outfit_id="neural")]) as fallback:
            people = pipeline.classify(np.zeros((8, 24, 3), dtype="u1"),
                                       [(0, 0, 8, 8), (8, 0, 16, 8), (16, 0, 24, 8)], include_rank=True)
        self.assertEqual(len(fallback.call_args.args[0]), 2)
        self.assertEqual([person["outfit_id"] for person in people], ["extra", "neural", None])
        self.assertEqual(people[0]["_ranked_outfit"], "extra")

    def test_margin_is_used_when_calibrated(self):
        model = dict(threshold=.9, margin=.01, outfit_gap_weight=2.)
        accepted = accept_outfits(np.array([.8, .8]), np.array([.06, .02]), model)
        self.assertEqual(accepted.tolist(), [True, False])

    def test_live_displays_only_verified_tracks(self):
        pipeline = Mock()
        pipeline.detector.boxes.return_value = [((0, 0, 8, 8), .9), ((8, 0, 16, 8), .8)]
        pipeline.classify.return_value = [
            {"member": None, "outfit_id": None},
            {"member": "bella", "outfit_id": None, "outfit_status": "unknown"},
        ]
        live = Live(pipeline)
        image = np.zeros((8, 16, 3), dtype=np.uint8)
        try:
            self.assertEqual(live.update(image), [])
            live.future.result(timeout=2)
            shown = live.update(image)
            self.assertEqual([item["member"] for item in shown], ["bella"])
            key = shown[0]["track_id"]
            live.future = Future()
            live.future.set_result(([key], [{"member": None, "outfit_id": None}]))
            self.assertEqual(live.update(image), [])
        finally:
            live.close()

    def test_tracker_reuses_a_short_occlusion_but_drops_a_replacement(self):
        tracker = Tracks()
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        box = (2, 2, 22, 22)
        first = tracker.update(image, [box])
        key = next(iter(first))
        first[key].label = {"member": "bella"}
        self.assertEqual(tracker.update(image, []), {})
        restored = tracker.update(image, [box])
        self.assertEqual(restored[key].label["member"], "bella")
        replacement = tracker.update(np.full_like(image, 255), [box])
        self.assertNotIn(key, replacement)
        self.assertEqual(next(iter(replacement.values())).label, {})

    def test_recent_outfit_holds_only_if_current_identity_and_rank_agree(self):
        history = OutfitHistory()
        matched = dict(member="bella", outfit_id="zv-0001", outfit="测试衣服", outfit_status="matched")
        unknown = dict(member="bella", outfit_id=None, outfit=None, outfit_status="unknown")
        history.apply(matched, "zv-0001", 10.)
        still = history.apply(unknown, "zv-0001", 10.5)
        self.assertEqual(still["outfit_id"], "zv-0001")
        self.assertEqual(history.apply(unknown, "zv-0001", 10.8)["outfit_status"], "unknown")
        history.apply(matched, "zv-0001", 12.)
        self.assertEqual(history.apply(unknown, "zv-0002", 12.2)["outfit_status"], "unknown")
        history.apply(matched, "zv-0001", 13.)
        hidden = dict(unknown, member=None)
        self.assertIsNone(history.apply(hidden, "zv-0001", 13.1)["outfit_id"])

    def test_short_occlusion_depends_on_elapsed_time_at_60_hz(self):
        tracks = Tracks()
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        box = (2, 2, 22, 22)
        original = tracks.update(image, [box], timestamp=0)
        for tick in range(1, 12):
            tracks.update(image, [], timestamp=tick / 60)
        self.assertEqual(list(tracks.update(image, [box], timestamp=.2)), list(original))
        self.assertNotEqual(list(tracks.update(image, [box], timestamp=.5)), list(original))

