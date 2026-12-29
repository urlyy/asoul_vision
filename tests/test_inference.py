"""Exercise the public RGB pipeline without downloading or loading model weights."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision.cascade import ReviewedDetector
from asoul_vision.detector import PersonDetector
from asoul_vision.pipeline import Pipeline
from asoul_vision.temporal import OutfitHistory
from asoul_vision.video import stream_predictions


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((8, 48, 3), np.uint8)
        self.boxes = [(x, 0, x + 8, 8) for x in range(0, 48, 8)]
        self.pairs = [["bella", "coat"], ["diana", "dress"]]
        self.catalog = {key: dict(id=key, member=member, name="团服") for member, key in self.pairs}
        self.enterContext(patch("asoul_vision.pipeline.load_outfits", return_value=self.catalog))
        self.loaded = []
        for module in ("pipeline", "cascade", "detector"):
            self.enterContext(patch(f"asoul_vision.{module}.session", side_effect=self.load))
        directory = self.enterContext(patch("asoul_vision.cascade.MODEL_DIR"))
        directory.__truediv__.return_value.read_text.return_value = json.dumps(
            dict(pairs=self.pairs, coef=[0.0] * 6, intercept=-1.0, minimum=6.0, confusions=[])
        )

    def load(self, name):
        self.loaded.append(name)
        net = Mock()
        net.get_providers.return_value = ["CPUExecutionProvider"]
        net.get_modelmeta.return_value.custom_metadata_map = dict(
            pairs=json.dumps(self.pairs), side="8", threshold="6", gap_weight="2", defer_below="10"
        )
        return net

    def test_default_stack_and_primary_only_mode(self):
        default = Pipeline()
        self.assertIsInstance(default.detector, ReviewedDetector)
        self.assertCountEqual(
            self.loaded,
            [
                "person-yolo26n.onnx",
                "person-yolo26s.onnx",
                "member-outfit-dinov3.onnx",
                "member-outfit-review.onnx",
                "member-outfit-visibility.onnx",
            ],
        )
        self.loaded.clear()
        primary = Pipeline(cascade=False)
        self.assertIsInstance(primary.detector, PersonDetector)
        self.assertIsNone(primary.reviewer)
        self.assertCountEqual(self.loaded, ["person-yolo26n.onnx", "member-outfit-dinov3.onnx"])

    def test_incompatible_catalog_fails_before_returning_any_label(self):
        self.catalog["coat"]["member"] = "diana"
        with self.assertRaisesRegex(ValueError, "coat"):
            Pipeline()

    def test_confidence_includes_margin_and_rejected_boxes_are_opt_in(self):
        pipeline = Pipeline(cascade=False)
        pipeline.detector.boxes = Mock(return_value=[(box, 0.9) for box in self.boxes[:3]])
        pipeline.joint.run.return_value = [np.array([[4.0, 3.0], [5.0, 4.9], [1.0, 7.0]])]
        shown = pipeline.predict(self.image)
        self.assertEqual(
            [(p["member"], p["outfit_id"]) for p in shown], [("bella", "coat"), ("diana", "dress")]
        )
        self.assertEqual([p["outfit"] for p in shown], ["团服", "团服"])
        self.assertEqual(shown[0]["outfit_score"], 4.0)
        all_people = pipeline.predict(self.image, include_rejected=True)
        self.assertEqual(
            all_people[1],
            {
                "member": None,
                "outfit_id": None,
                "outfit": None,
                "outfit_status": "rejected",
                "box": list(self.boxes[1]),
            },
        )
        json.dumps(all_people, allow_nan=False)

    def test_adapter_requires_a_margin_for_each_crop(self):
        pipeline = Pipeline(cascade=False)
        pipeline.has_adapter = True
        logits = np.array([[10., 1.]])
        for output in ([logits], [logits, np.zeros_like(logits)]):
            pipeline.joint.run.return_value = output
            with self.assertRaisesRegex(ValueError, "输出维度"):
                pipeline.classify(self.image, self.boxes[:1])

    def test_adapter_blocks_revival_and_can_correct_a_pair(self):
        pipeline = Pipeline(cascade=False)
        pipeline.has_adapter = True
        pipeline.joint.run.return_value = [
            np.array([[10., 1.], [6., 5.]]),
            np.array([[0., 0., -1.], [0., 3., 1.]]),
        ]
        rejected, corrected = pipeline.classify(self.image, self.boxes[:2], include_rank=True)
        self.assertEqual(rejected["outfit_status"], "rejected")
        self.assertNotIn("_joint_evidence", rejected)
        self.assertEqual(corrected["outfit_id"], "dress")

    def test_adapter_preserves_an_accepted_pair_on_a_near_tie(self):
        pipeline = Pipeline(cascade=False)
        pipeline.has_adapter = True
        pipeline.joint.run.return_value = [
            np.array([[7., 5.], [7., 5.]]),
            np.array([[0., 2.2, 1.], [0., 2.2, -1.]]),
        ]
        kept, blocked = pipeline.classify(self.image, self.boxes[:2])
        self.assertEqual(kept["outfit_id"], "coat")
        self.assertEqual(blocked["outfit_status"], "rejected")

    def test_crop_order_across_batches_and_empty_input(self):
        pipeline = Pipeline(cascade=False)
        self.assertEqual(pipeline.classify(self.image, []), [])
        pipeline.joint.run.assert_not_called()
        for i, (x, y, right, bottom) in enumerate(self.boxes):
            self.image[y:bottom, x:right, 0] = i
        pipeline.joint.run.side_effect = [[np.array([[8.0, 1.0]] * 4)], [np.array([[1.0, 8.0]] * 2)]]
        people = pipeline.classify(self.image, self.boxes)
        batches = [call.args[1]["rgb"] for call in pipeline.joint.run.call_args_list]
        self.assertEqual([len(b) for b in batches], [4, 2])
        self.assertEqual(np.concatenate(batches)[:, 0, 0, 0].tolist(), list(range(6)))
        self.assertEqual([p["box"] for p in people], list(map(list, self.boxes)))
        self.assertEqual([p["member"] for p in people], ["bella"] * 4 + ["diana"] * 2)

    def test_verified_history_and_ambiguous_rejection(self):
        pipeline = Pipeline(cascade=False)
        history = OutfitHistory()

        def observe(now, scores):
            pipeline.joint.run.return_value = [np.array([scores])]
            (label,) = pipeline.classify(self.image, self.boxes[:1], include_rank=True)
            return history.apply(label, label.pop("_ranked_outfit"), now)["outfit_id"]

        self.assertEqual(observe(0.0, [9.0, 1.0]), "coat")
        self.assertEqual(observe(0.1, [3.8, 2.8]), "coat")
        # The visibility policy can withhold all evidence for known confusions.
        rejected = dict(member=None, outfit_id=None, outfit_status="rejected")
        self.assertIsNone(history.apply(rejected, None, 0.2)["outfit_id"])
        self.assertIsNone(observe(0.3, [3.8, 2.8]))

    def test_named_unknown_and_rejection_cannot_carry_a_ranked_label(self):
        pipe = Pipeline(cascade=False)
        pipe.detector.boxes = Mock(return_value=[(box, 0.9) for box in self.boxes[:3]])
        pipe.open_set = Mock()
        pipe.open_set.decide.side_effect = [None, ("unknown", "diana"), ("rejected", None)] * 2
        pipe.joint.run.return_value = [np.array([[9., 1.]] * 3), np.zeros((3, 152)), np.ones((3, 1536))]
        matched, unknown = pipe.predict(self.image)
        self.assertEqual(matched["outfit_status"], "matched")
        self.assertEqual(unknown, dict(member="diana", outfit_status="unknown", outfit_id=None,
                                      outfit=None, box=list(self.boxes[1])))
        labels = pipe.classify(self.image, self.boxes[:3], include_rank=True)
        self.assertEqual(labels[2]["outfit_status"], "rejected")
        self.assertTrue(all("_joint_evidence" not in p for p in labels[1:]))


class VideoTests(unittest.TestCase):
    def test_file_seek_fallback_timestamps_and_cleanup(self):
        with (
            patch("asoul_vision.video.cv2.VideoCapture") as constructor,
            patch("asoul_vision.video.Pipeline") as pipeline,
            patch("asoul_vision.video.Live") as live,
        ):
            capture = constructor.return_value
            capture.get.side_effect = [25.0, 800.0, 1000.0, 1000.0, 1081.0]
            capture.read.return_value = True, np.zeros((8, 16, 3), np.uint8)
            live.return_value.update.return_value = []
            frames = list(stream_predictions(__file__, start=1.0, duration=0.08))
        pipeline.assert_called_once_with()
        live.assert_called_once_with(pipeline.return_value, asynchronous=False, temporal=True)
        self.assertEqual([frame["timestamp"] for frame in frames], [1.0, 1.04])
        capture.release.assert_called_once()
        live.return_value.close.assert_called_once()

    def test_network_input_does_not_allow_file_seek(self):
        with patch("asoul_vision.video.cv2.VideoCapture") as constructor:
            with self.assertRaises(ValueError):
                next(stream_predictions("https://example.invalid/video", start=1.0))
            constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
