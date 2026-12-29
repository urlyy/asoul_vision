"""Causal tracking tests independent of model weights and GPU availability."""

import json
import os
import unittest
from concurrent.futures import Future
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision import coreml
from asoul_vision.adaptive import AdaptiveSession
from asoul_vision.cli import main
from asoul_vision.live import Live, _worker_reply, load_worker_pipeline, worker
from asoul_vision.temporal import OutfitHistory
from asoul_vision.tracking import Tracks
from asoul_vision.training.evaluate_live import replay


class Detector:
    def __init__(self):
        self.strong = []
        self.weak = []

    def boxes(self, image):
        return self.strong

    def boxes_with_weak(self, image):
        return self.strong, self.weak


def observation(name, first, second, *, threshold=4.0, weight=0.0, member="bella"):
    scores = {name: first, ("skirt" if name == "coat" else "coat"): second}
    accepted = first + weight * (first - second) >= threshold
    return dict(
        member=member if accepted else None,
        outfit_id=name if accepted else None,
        outfit=name if accepted else None,
        outfit_status="matched" if accepted else "rejected",
        _ranked_outfit=name,
        _joint_evidence=(scores, second, threshold, weight),
    )


class LiveContinuity(unittest.TestCase):
    def unknown_scene(self):
        self.image = np.full((220, 320, 3), 70, np.uint8)
        self.box = (5, 5, 95, 185)
        self.pipe.detector.strong = [(self.box, 0.9)]
        unknown = dict(outfit_status="unknown", member="bella", outfit=None, outfit_id=None)
        self.pipe.classify.return_value = [unknown]
        return unknown

    def pose(self, index):
        frame = self.image.copy()
        x = 15 + 10 * index
        frame[30:160, x:x+19] = 130
        return frame

    def confirm_unknown(self):
        for i in range(3):
            self.assertFalse(self.live.update(self.pose(i), timestamp=i / 5))
        shown = self.live.update(self.pose(3), timestamp=.6)
        self.live.update(self.pose(4), timestamp=.8)
        self.live.update(self.pose(5), timestamp=1)
        self.assertEqual(shown[0]["member"], "bella")
        self.assertIsNone(shown[0]["outfit_id"])
        self.assertNotIn("_unknown_view", shown[0])
        return shown[0]["track_id"]

    def test_unknown_with_a_strong_catalog_rival_takes_longer(self):
        unknown = self.unknown_scene()
        unknown["_catalog_conflict"] = True
        for i in range(10):
            self.assertFalse(self.live.update(self.pose(i % 6), timestamp=i / 5))
        frame = self.pose(0)
        frame[30:160, 36:64] = 140
        (shown,) = self.live.update(frame, timestamp=2)
        self.assertEqual(shown["outfit_status"], "unknown")
        self.assertNotIn("_catalog_conflict", shown)

    def test_unknown_requires_distinct_views_over_time_and_resets_on_member_change(self):
        unknown = self.unknown_scene()
        key = self.confirm_unknown()
        self.pipe.classify.return_value = [dict(unknown, member="diana")]
        self.live.update(self.pose(4), timestamp=1.2)
        self.live.update(self.pose(3), timestamp=1.4)
        self.assertFalse(self.live.update(self.pose(2), timestamp=1.5))
        self.assertEqual(self.live.tracks.recent[key].outfit_history.pending_member, "diana")
        self.pipe.classify.return_value = [dict(unknown, member=None, outfit_status="rejected")]
        self.assertFalse(self.live.update(self.pose(1), timestamp=1.7))
        self.assertIsNone(self.live.tracks.recent[key].outfit_history.pending_member)

    def test_repeated_stills_brightness_changes_and_overlays_do_not_add_votes(self):
        self.unknown_scene()
        for i in range(20):
            frame = self.pose(i % 2) + (i % 3) * 6
            frame[:20, :20] = i
            self.assertFalse(self.live.update(frame, timestamp=i / 5))
        self.assertLessEqual(len(next(iter(self.live.tracks.recent.values())).outfit_history.views), 2)

    def test_detection_jitter_over_a_static_person_is_not_motion(self):
        self.unknown_scene()
        still = self.image.copy()
        still[:, ::6] = 245
        for i in range(15):
            shift = (i % 5) - 2
            self.pipe.detector.strong = [((5 + shift, 5, 95 + shift, 185), .9)]
            self.assertFalse(self.live.update(still, timestamp=i / 5))

    def test_unknown_expires_if_inference_stalls_or_frame_freezes(self):
        for stalled in (False, True):
            self.live.reset()
            self.unknown_scene()
            self.confirm_unknown()
            if stalled:
                self.live.future = Future()
            for i in range(6, 14):
                shown = self.live.update(self.pose(3), timestamp=i / 5)
            self.assertFalse(shown)

    def test_known_or_weak_frame_interrupts_unknown_votes(self):
        unknown = self.unknown_scene()
        for i in range(5):
            self.assertFalse(self.live.update(self.pose(i % 2), timestamp=i / 5))
        self.pipe.classify.return_value = [observation("coat", 8.0, 1.0)]
        (shown,) = self.live.update(self.pose(5), timestamp=1)
        self.assertEqual(shown["outfit_id"], "coat")
        self.pipe.classify.return_value = [unknown]
        for i in range(6, 11):
            self.live.update(self.pose(i % 6), timestamp=i / 5)
        self.pipe.detector.strong = []
        self.pipe.detector.weak = [(self.box, 0.25)]
        self.assertFalse(self.live.update(self.pose(5), timestamp=2.2))
        self.assertTrue(all(not t.outfit_history.views for t in self.live.tracks.recent.values()))

    def test_frame_only_updates_without_waiting_for_the_tracker(self):
        image = np.zeros((220, 320, 3), np.uint8)
        self.pipe.detector.strong = [((5, 5, 95, 185), 0.9)]
        unknown = dict(outfit_status="unknown", member="bella", outfit=None, outfit_id=None)
        self.pipe.classify.side_effect = [[unknown], [dict(unknown, member=None, outfit_status="rejected")]]
        live = Live(self.pipe, asynchronous=True, temporal=False)
        self.addCleanup(live.close)
        self.assertEqual(live.update(image, timestamp=0)[0]["outfit_status"], "unknown")
        self.assertFalse(live.update(image + 1, timestamp=0.05))

    def test_shrinking_box_cancels_unknown_votes_and_delayed_results(self):
        unknown = self.unknown_scene()
        key = self.confirm_unknown()
        small = (13, 22, 86, 167)
        self.live.future = Future()
        self.live.unknown_sources = {key: 1.01}
        self.pipe.detector.strong = [(small, 0.9)]
        self.assertFalse(self.live.update(self.pose(5), timestamp=1.1))
        self.assertIn(key, self.live.tracks.recent)
        self.pipe.detector.strong = [(self.box, 0.9)]
        self.live.future.set_result(([key], [unknown]))
        self.assertFalse(self.live.update(self.pose(4), timestamp=1.2))
        self.assertFalse(self.live.update(self.pose(3), timestamp=1.4))

    def setUp(self):
        self.image = np.zeros((100, 160, 3), np.uint8)
        self.box = (5, 5, 45, 95)
        self.pipe = Mock(detector=Detector())
        self.pipe.classify.return_value = [observation("coat", 8.0, 1.0)]
        self.live = Live(self.pipe, asynchronous=False)
        self.live.temporal = True
        self.addCleanup(self.live.close)

    def test_one_screen_frame_returns_the_classification_and_releases_capture(self):
        self.pipe.detector.strong = [(self.box, 0.9)]
        with (
            patch("asoul_vision.pipeline.Pipeline", return_value=self.pipe),
            patch("asoul_vision.screen_capture.MonitorCapture") as monitor,
            patch("sys.stdout", new_callable=StringIO) as out,
        ):
            monitor.return_value.grab.return_value = self.image
            self.assertEqual(main(["screen", "--frames", "1"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual((result["width"], result["height"]), (160, 100))
        self.assertEqual(result["people"][0]["outfit_id"], "coat")
        monitor.return_value.grab.assert_called_once_with()
        monitor.return_value.close.assert_called_once_with()

    def test_gradual_appearance_change_keeps_a_confirmed_label(self):
        self.pipe.detector.strong = [(self.box, 0.9)]
        (first,) = self.live.update(self.image, timestamp=0)
        self.live.update(self.image + 20, timestamp=0.1)
        # The last step is small, although the running average now lags behind.
        (current,) = self.live.update(self.image + 52, timestamp=0.2)
        self.assertEqual(current["track_id"], first["track_id"])
        self.assertEqual(current["outfit_id"], "coat")
        self.pipe.classify.assert_called_once()

    def test_gradual_change_does_not_delay_reclassification_of_an_unknown(self):
        self.pipe.detector.strong = [(self.box, 0.9)]
        self.pipe.classify.side_effect = [[observation("coat", 2.0, 1.0)], [observation("coat", 8.0, 1.0)]]
        self.assertFalse(self.live.update(self.image, timestamp=0))
        self.assertFalse(self.live.update(self.image + 20, timestamp=0.1))
        (current,) = self.live.update(self.image + 52, timestamp=0.2)
        self.assertEqual(current["outfit_id"], "coat")
        self.assertEqual(self.pipe.classify.call_count, 2)

    def test_weak_box_requires_verification_and_never_refreshes_a_track(self):
        self.pipe.detector.weak = [(self.box, 0.3)]
        self.assertEqual(self.live.update(self.image, timestamp=0.0), [])
        self.pipe.classify.assert_not_called()
        self.pipe.detector.strong = [(self.box, 0.9)]
        (first,) = self.live.update(self.image, timestamp=0.1)
        self.assertFalse(any(k.startswith("_") for k in first))
        key = first["track_id"]
        self.pipe.detector.strong = []
        moved = (8, 5, 48, 95)
        self.pipe.detector.weak = [(moved, 0.3)]
        for now in (0.15, 0.25, 0.35):
            (shown,) = self.live.update(self.image, timestamp=now)
            self.assertEqual((shown["track_id"], shown["box"]), (key, list(moved)))
            saved = self.live.tracks.recent[key]
            self.assertEqual(
                (saved.box, saved.seen_at, saved.outfit_history.confirmed_at), (self.box, 0.1, 0.1)
            )
        self.assertEqual(self.live.update(self.image, timestamp=0.38), [])
        self.pipe.classify.assert_called_once()

    def test_auxiliary_group_member_needs_two_similar_observations_after_a_cut(self):
        extra = (115, 0, 155, 95)

        class GroupDetector(Detector):
            def additional_people(self, image, detections):
                return [(extra, 0.8)]

        self.pipe.detector = GroupDetector()
        self.pipe.detector.strong = [(self.box, 0.9), ((55, 5, 95, 95), 0.85)]
        self.pipe.classify.side_effect = lambda _, boxes, **kw: [observation("coat", 8.0, 1.0) for _ in boxes]
        self.assertEqual(len(self.live.update(self.image, timestamp=0)), 2)
        changed = self.image.copy()
        changed[:, 115:155] = 80
        self.assertEqual(len(self.live.update(changed, timestamp=0.05)), 2)
        self.assertEqual(len(self.live.update(changed, timestamp=0.10)), 3)
        self.live.reset()
        self.assertEqual(len(self.live.update(changed, timestamp=0.15)), 2)
        self.assertEqual(len(self.live.update(changed, timestamp=0.60)), 2)
        self.pipe.detector.strong.pop()
        self.assertEqual(len(self.live.update(changed, timestamp=0.65)), 1)

    def test_crossing_or_appearance_change_cannot_borrow_a_label(self):
        other = (18, 5, 58, 95)
        for prior, weak, change in (
            ([self.box, other], [self.box], False),
            ([self.box], [self.box, other], False),
            ([self.box], [self.box], True),
        ):
            with self.subTest(prior=prior, weak=weak, change=change):
                tracker = Tracks()
                for item in tracker.update(self.image, prior, timestamp=0.0).values():
                    item.label = dict(member="bella")
                frame = self.image.copy()
                if change:
                    frame[:, :50] = 180
                self.assertFalse(tracker.update(frame, [], weak_boxes=weak, timestamp=0.05))

    def test_missing_and_nested_detections_never_duplicate_a_strong_box(self):
        self.pipe.detector.strong = [(self.box, 0.9)]
        self.live.update(self.image, timestamp=0.0)
        self.pipe.detector.strong = [((0, 0, 150, 100), 0.8)]
        self.pipe.detector.weak = [(self.box, 0.3)]
        self.assertEqual(len(self.live.update(self.image, timestamp=0.05)), 1)
        self.live.temporal = False
        self.pipe.detector.strong = []
        self.assertEqual(self.live.update(self.image, timestamp=0.1), [])

    def test_new_neighbor_rechecked_without_suppressing_real_duplicates(self):
        other = (23, 5, 63, 95)
        self.pipe.detector.strong = [(self.box, 0.9)]
        self.live.update(self.image, timestamp=0.0)
        self.pipe.detector.strong.append((other, 0.8))
        pair = self.live.update(self.image, timestamp=0.1)
        self.assertEqual([p["member"] for p in pair], ["bella", "bella"])
        self.pipe.classify.return_value = [observation("skirt", 8.0, 1.0, member="diana")]
        corrected = self.live.update(self.image + 1, timestamp=0.3)
        self.assertEqual([p["member"] for p in corrected], ["bella", "diana"])
        self.assertEqual(self.pipe.classify.call_args.args[1], [other])

    def test_pending_result_does_not_cross_a_cut_or_an_occlusion(self):
        self.pipe.detector.strong = [(self.box, 0.9)]
        (shown,) = self.live.update(self.image, timestamp=0.0)
        key = shown["track_id"]
        self.live.future = Future()
        self.live.future.set_result(([key], [observation("skirt", 8.0, 1.0)]))
        self.pipe.detector.strong = []
        self.pipe.detector.weak = [(self.box, 0.3)]
        (borrowed,) = self.live.update(self.image, timestamp=0.05)
        self.assertEqual(borrowed["outfit_id"], "coat")
        self.assertEqual(self.live.tracks.recent[key].label["outfit_id"], "coat")
        self.live.future = Future()
        self.live.future.set_result(([key], [observation("coat", 8.0, 1.0)]))
        self.assertEqual(self.live.update(np.full_like(self.image, 255), timestamp=0.1), [])
        self.assertEqual(self.live.scene_generation, 1)
        self.assertFalse(self.live.tracks.recent)

    @patch("asoul_vision.training.evaluate_live.cv2.VideoCapture")
    def test_replay_scores_only_annotations_even_between_strides(self, video):
        capture = video.return_value
        capture.get.return_value = 30.0
        capture.grab.side_effect = [True, True, True, False]
        capture.retrieve.return_value = (True, self.image)
        self.pipe.detector.strong = [(self.box, 0.9)]
        target = dict(member="bella", outfit_id="coat", box=self.box)
        clip = dict(path=__file__, anchors=[dict(frame=1, people=[target])])
        result = replay(self.pipe, clip, stride=2, lag=True)
        self.assertEqual((result["anchors"], result["correct"]), (1, 1))
        self.assertEqual((result["frames"], result["displayed"]), (3, 2))
        capture.release.assert_called_once()


class TrackContinuity(unittest.TestCase):
    def test_camera_pan_recovers_current_box_without_waiting_or_extrapolating(self):
        image = np.random.default_rng(7).integers(0, 256, (144, 256, 3), dtype=np.uint8)
        box = (75, 34, 95, 116)
        moved = (87, 34, 107, 116)
        tracker = Tracks()
        (key,) = tracker.update(image, [box], timestamp=0)
        tracker.recent[key].label = {"member": "bella"}
        shifted = np.roll(image, 12, axis=1)
        current = tracker.update(shifted, [moved], timestamp=1 / 60)
        self.assertEqual(list(current), [key])
        self.assertEqual(current[key].box, moved)
        self.assertEqual(current[key].label["member"], "bella")
        with patch("asoul_vision.tracking._camera_motion") as estimate:
            self.assertEqual(list(tracker.update(shifted, [moved], timestamp=2 / 60)), [key])
            estimate.assert_not_called()
        tracker.clear()
        self.assertIsNone(tracker.camera_frame)

    def test_camera_pan_rejects_ambiguous_stale_or_changed_people(self):
        image = np.zeros((144, 256, 3), np.uint8)
        box = (75, 34, 95, 116)
        moved = (115, 34, 135, 116)
        for prior, boxes, now, change in (
            ([box], [moved, (119, 34, 139, 116)], 0.05, False),
            ([box, (79, 34, 99, 116)], [moved], 0.05, False),
            ([box], [moved], 0.20, False),
            ([box], [moved], 0.05, True),
        ):
            with self.subTest(prior=prior, boxes=boxes, now=now, change=change):
                tracker = Tracks()
                original = tracker.update(image, prior, timestamp=0)
                with patch("asoul_vision.tracking._camera_motion", return_value=(1, 40, 0)):
                    current = tracker.update(image + (180 if change else 0), boxes, timestamp=now)
                self.assertTrue(current.keys().isdisjoint(original))

    def test_recent_appearance_alone_cannot_override_an_uncertain_match(self):
        box = (0, 0, 40, 80)
        neighbor = (10, 0, 50, 80)
        image = np.zeros((80, 60, 3), np.uint8)
        for mid, end, boxes, now in (
            (20, 58, [box], 0.2),  # abrupt change since the last frame
            (35, 68, [box], 0.2),  # too far from the running average
            (20, 52, [neighbor], 0.2),  # insufficient overlap
            (20, 52, [box, neighbor], 0.2),  # competing detections
            (20, 52, [box], 0.3),  # stale observation
        ):
            with self.subTest(mid=mid, end=end, boxes=boxes, now=now):
                tracker = Tracks()
                (key,) = tracker.update(image, [box], timestamp=0)
                tracker.recent[key].label = {"member": "bella"}
                tracker.update(image + mid, [box], timestamp=0.1)
                self.assertNotIn(key, tracker.update(image + end, boxes, timestamp=now))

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

    def test_one_edge_crop_keeps_the_id_without_imparting_vertical_velocity(self):
        image = np.zeros((200, 120, 3), dtype=np.uint8)
        image[20:68] = 160
        full, lower = (20, 20, 80, 180), (20, 68, 80, 180)
        tracker = Tracks()
        (key,) = tracker.update(image, [full], timestamp=0)
        for tick, box in enumerate([lower] * 6 + [full], 1):
            current = tracker.update(image, [box], timestamp=tick / 60)
            self.assertEqual(list(current), [key])
            self.assertEqual(current[key].velocity, (0.0, 0.0))

    def test_one_edge_crop_requires_a_recent_isolated_match(self):
        image = np.zeros((200, 120, 3), dtype=np.uint8)
        image[20:68] = 160
        full, lower = (20, 20, 80, 180), (20, 68, 80, 180)
        cases = [
            ([full], [lower], 0.20),
            ([full, (24, 20, 84, 180)], [lower], 0.04),
            ([full], [lower, (24, 68, 84, 180)], 0.04),
        ]
        for previous, boxes, timestamp in cases:
            with self.subTest(previous=previous, boxes=boxes, timestamp=timestamp):
                tracker = Tracks()
                original = tracker.update(image, previous, timestamp=0)
                current = tracker.update(image, boxes, timestamp=timestamp)
                self.assertTrue(original.keys().isdisjoint(current))
                self.assertEqual(len(current), len(boxes))

    def test_short_occlusion_depends_on_elapsed_time_at_60_hz(self):
        tracks = Tracks()
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        box = (2, 2, 22, 22)
        original = tracks.update(image, [box], timestamp=0)
        for tick in range(1, 12):
            tracks.update(image, [], timestamp=tick / 60)
        self.assertEqual(list(tracks.update(image, [box], timestamp=0.2)), list(original))
        self.assertNotEqual(list(tracks.update(image, [box], timestamp=0.5)), list(original))


class WorkerReplies(unittest.TestCase):
    def test_desktop_worker_protocol_and_cleanup(self):
        out = StringIO()
        commands = StringIO("overlay -1920 0 0 1080\npause\n")
        with (
            patch.dict(os.environ, ZV_DESKTOP="1", ZV_DEVICE="cpu"),
            patch("asoul_vision.live.ctypes"),
            patch("asoul_vision.live.sys.stdin", commands),
            patch("asoul_vision.live.MonitorCapture") as monitor,
            patch("asoul_vision.live.load_worker_pipeline") as load,
            patch("asoul_vision.live.inference_device_name", return_value="test CPU"),
        ):
            monitor.return_value.grab.return_value = np.zeros((10, 20, 3), np.uint8)
            load.return_value.joint.get_providers.return_value = ["CPUExecutionProvider"]
            load.return_value.detector = Detector()
            worker(out)
        load.assert_called_once_with()
        monitor.return_value.grab.assert_called_once_with((-1920, 0, 0, 1080))
        self.assertEqual(monitor.return_value.close.call_count, 2)  # Pause and exit.
        self.assertEqual(
            list(map(json.loads, out.getvalue().splitlines())),
            [
                {"status": "models"},
                {"status": "capture"},
                dict(
                    people=[], width=20, height=10, scene_generation=0, device="CPU", device_name="test CPU"
                ),
                {"paused": True},
            ],
        )

    def test_critical_memory_suspends_capture_until_recovered(self):
        out = StringIO()
        with (
            patch.dict(os.environ, ZV_DESKTOP="1", ZV_DEVICE="cpu"),
            patch("asoul_vision.live.ctypes"),
            patch("asoul_vision.live.sys.stdin", StringIO("overlay 0 0 20 10\n" * 4)),
            patch("asoul_vision.live.MonitorCapture") as monitor,
            patch("asoul_vision.live.load_worker_pipeline") as load,
            patch("asoul_vision.live.inference_device_name", return_value=None),
            patch("asoul_vision.live.available_commit_mib", side_effect=[8192, 2048, 500, 1024, 1600]),
            patch("asoul_vision.live.sleep"),
        ):
            monitor.return_value.grab.return_value = np.zeros((10, 20, 3), np.uint8)
            load.return_value.joint.get_providers.return_value = ["CPUExecutionProvider"]
            load.return_value.detector = Detector()
            worker(out)
        frames = [item for item in map(json.loads, out.getvalue().splitlines()) if "people" in item]
        self.assertEqual([item["device"] for item in frames], ["CPU", "系统内存不足，等待恢复",
                                                              "系统内存不足，等待恢复", "CPU"])
        self.assertEqual([item["scene_generation"] for item in frames], [0, 1, 1, 1])
        self.assertEqual(monitor.return_value.grab.call_count, 2)
        load.assert_called_once()

    def test_memory_error_never_reloads_cpu_and_gives_actionable_error(self):
        out = StringIO()
        with (
            patch.dict(os.environ, ZV_DESKTOP="1", ZV_DEVICE="auto", ZV_WORKER_CUDA_PROBE="1"),
            patch("asoul_vision.live.ctypes"),
            patch("asoul_vision.live.sys.stdin", StringIO("overlay 0 0 20 10\n")),
            patch("asoul_vision.live.sys.stderr", StringIO()),
            patch("asoul_vision.live.available_commit_mib", return_value=8192),
            patch("asoul_vision.live.Pipeline", side_effect=MemoryError()) as load,
        ):
            worker(out)
        load.assert_called_once()
        self.assertIn("系统内存不足", json.loads(out.getvalue().splitlines()[-1])["error"])

    def test_desktop_worker_keeps_screen_permission_instructions(self):
        out = StringIO()
        message = "请在系统设置中允许屏幕录制。"
        with (
            patch.dict(os.environ, ZV_DESKTOP="1"),
            patch("asoul_vision.live.ctypes"),
            patch("asoul_vision.live.sys.stdin", StringIO("overlay 0 0 160 100\n")),
            patch("asoul_vision.live.sys.stderr", StringIO()),
            patch("asoul_vision.live.MonitorCapture") as monitor,
            patch("asoul_vision.live.load_worker_pipeline") as load,
        ):
            load.return_value.joint.get_providers.return_value = ["CPUExecutionProvider"]
            monitor.return_value.grab.side_effect = PermissionError(message)
            worker(out)
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1]), {"error": message})
        monitor.return_value.close.assert_called_once_with()

    def test_cuda_prepares_secondary_detectors_before_adaptive_routing(self):
        with (
            patch.dict(os.environ, ZV_DEVICE="auto", ZV_WORKER_CUDA_PROBE="1"),
            patch.object(coreml, "mode", return_value="cpu"),
            patch("asoul_vision.live.rgb") as sample,
            patch("asoul_vision.live.Pipeline") as constructor,
            patch("asoul_vision.live.enable_adaptive") as adaptive,
        ):
            pipeline = constructor.return_value
            pipeline.detector.model.get_providers.return_value = ["CUDAExecutionProvider"]
            def route(p, *, cuda):
                self.assertTrue(cuda)
                p.detector.warmup_fallbacks.assert_called_once_with(sample.return_value)

            adaptive.side_effect = route
            self.assertIs(load_worker_pipeline(), pipeline)
            pipeline.predict.assert_called_once_with(sample.return_value)
            adaptive.assert_called_once_with(pipeline, cuda=True)

    def test_cuda_probe_falls_back_only_in_auto_mode(self):
        for device in ("auto", "gpu"):
            with (
                self.subTest(device=device),
                patch.dict(os.environ, ZV_DEVICE=device, ZV_WORKER_CUDA_PROBE="1", ZV_REQUIRE_CUDA="1"),
                patch("asoul_vision.live.available_commit_mib", return_value=8192),
                patch("asoul_vision.live.sys.stderr", StringIO()),
                patch("asoul_vision.live.rgb"),
                patch("asoul_vision.live.Pipeline") as constructor,
            ):
                gpu, cpu = Mock(), Mock()
                gpu.predict.side_effect = RuntimeError("GPU failed")
                constructor.side_effect = [gpu, cpu]
                if device == "gpu":
                    with self.assertRaisesRegex(RuntimeError, "GPU failed"):
                        load_worker_pipeline()
                    constructor.assert_called_once_with()
                else:
                    self.assertIs(load_worker_pipeline(), cpu)
                    self.assertEqual((os.environ["ZV_CPU"], os.environ["ZV_REQUIRE_CUDA"]), ("1", "0"))

    def test_shutdown_only_swallows_closed_desktop_pipe(self):
        stream = Mock()
        stream.write.side_effect = BrokenPipeError()
        self.assertFalse(_worker_reply(stream, {}, True))
        with self.assertRaises(BrokenPipeError):
            _worker_reply(stream, {}, False)
        with patch("asoul_vision.live.os.name", "nt"):
            stream.write.side_effect = OSError(22, "Invalid argument")
            self.assertFalse(_worker_reply(stream, {}, True))
            stream.write.side_effect = OSError(5, "I/O error")
            with self.assertRaises(OSError):
                _worker_reply(stream, {}, True)


class CoreMLWorker(unittest.TestCase):
    def setUp(self):
        gpu = self.gpu = Mock()
        for model in (
            gpu.detector.model, gpu.detector.check.model, gpu.detector.zoom.model,
            gpu.joint, gpu.reviewer.net, gpu.reviewer.specialist.net
        ):
            model.get_providers.return_value = [coreml.PROVIDER]
        gpu.detector.boxes.return_value = []
        cpu = Mock(detector=Detector())
        cpu.joint.get_providers.return_value = ["CPUExecutionProvider"]
        self.load = self.enterContext(patch("asoul_vision.live.Pipeline"))
        self.load.side_effect = lambda: cpu if os.environ.get("ZV_CPU") == "1" else gpu
        self.pool = self.enterContext(patch("asoul_vision.adaptive.ThreadPoolExecutor"))

    def replies(self, mode, frames=1):
        out = StringIO()
        with (
            patch.dict(os.environ, ZV_DESKTOP="1", ZV_DEVICE=mode, ZV_CPU="0", ZV_WORKER_CUDA_PROBE="0"),
            patch.object(coreml, "mode", return_value=mode),
            patch("asoul_vision.live.ctypes"),
            patch("asoul_vision.live.sys.stdin", StringIO("overlay\n" * frames)),
            patch("asoul_vision.live.sys.stderr", StringIO()),
            patch("asoul_vision.live.MonitorCapture") as monitor,
            patch("asoul_vision.live.inference_device_name", return_value=None),
            patch("asoul_vision.live.rgb") as rgb,
        ):
            monitor.return_value.grab.return_value = np.zeros((10, 20, 3), np.uint8)
            worker(out)
        rgb.assert_called_once()
        self.assertEqual(rgb.call_args.args[0].name, "probe.webp")
        self.gpu.predict.assert_called_once_with(rgb.return_value)
        replies = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(replies[:2], [{"status": "models"}, {"status": "coreml"}])
        return replies[2:]

    def test_auto_reports_current_model_devices_and_closes_probe_pool(self):
        self.gpu.detector.check.model.get_providers.side_effect = [[coreml.PROVIDER], ["CPUExecutionProvider"]]
        capture, first, second = self.replies("auto", frames=2)
        self.assertEqual(capture, {"status": "capture"})
        self.assertIsInstance(self.gpu.joint, AdaptiveSession)
        self.assertEqual(first["device"], "检测模型(GPU) · 分类模型(GPU)")
        self.assertEqual(second["device"], "检测模型(部分CPU/部分GPU) · 分类模型(GPU)")
        self.pool.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_forced_gpu_stays_on_coreml(self):
        capture, frame = self.replies("gpu")
        self.assertEqual(capture, {"status": "capture"})
        self.assertEqual(frame["device"], "GPU")
        self.pool.assert_not_called()

    def test_auto_retries_failed_probe_on_cpu_before_capture(self):
        self.gpu.predict.side_effect = coreml.CoreMLError("Core ML failed")
        fallback, capture, frame = self.replies("auto")
        self.assertEqual([fallback, capture], [{"status": "cpu_fallback"}, {"status": "capture"}])
        self.assertEqual(frame["device"], "CPU")
        self.assertEqual(self.load.call_count, 2)
        self.pool.assert_not_called()

    def test_forced_gpu_reports_failed_probe_without_retry(self):
        self.gpu.predict.side_effect = coreml.CoreMLError("Core ML failed")
        (reply,) = self.replies("gpu")
        self.assertIn("Core ML", reply["error"])
        self.load.assert_called_once_with()
        self.pool.assert_not_called()


class OutfitFusion(unittest.TestCase):
    def apply(self, history, now, name, first, second, **kwargs):
        label = observation(name, first, second, **kwargs)
        return history.apply(label, label.pop("_ranked_outfit"), now)["outfit_id"]

    def test_several_views_can_support_a_drop_without_mixing_model_scales(self):
        # A single borderline view cannot justify this hold.
        for scale in (0.1, 1.0, 100.0):
            history = OutfitHistory()
            self.apply(history, 0.2, "coat", 4.8, 1.0)
            self.assertIsNone(self.apply(history, 0.4, "coat", 3.0, 1.0))
            history.clear()
            self.apply(history, 0.0, "coat", 3 * scale, 2 * scale, threshold=4 * scale, weight=2.0)
            self.apply(history, 0.2, "coat", 4.8, 1.0)
            self.assertEqual(self.apply(history, 0.4, "coat", 3.0, 1.0), "coat")
            self.assertEqual(history.confirmed_at, 0.2)
            self.assertIsNone(self.apply(history, 2.0, "coat", 3.0, 1.0))

    def test_unknown_track_and_member_change_require_fresh_evidence(self):
        history = OutfitHistory()
        for now in (0.0, 0.1, 0.2):
            self.assertIsNone(self.apply(history, now, "coat", 3.9, 1.0))
        self.apply(history, 0.4, "coat", 8.0, 1.0)
        self.assertIsNone(self.apply(history, 0.5, "skirt", 3.9, 3.8))
        self.assertEqual(self.apply(history, 0.6, "skirt", 4.1, 4.0, member="diana"), "skirt")
        self.assertIsNone(self.apply(history, 0.7, "coat", 3.9, 1.0))

    def test_strong_history_needs_current_separation_to_bridge_a_drop(self):
        history = OutfitHistory()
        for now in (0.0, 0.5, 1.0):
            self.apply(history, now, "coat", 7.0, 1.0)
        self.assertEqual(self.apply(history, 1.5, "coat", 1.5, 0.5, weight=1.0), "coat")
        self.assertIsNone(self.apply(history, 1.6, "coat", 2.5, 2.49, weight=1.0))
        self.assertEqual(history.confirmed_at, 1.0)

    def test_outfit_change_wins_on_strong_or_repeated_confirmation(self):
        history = OutfitHistory()
        self.apply(history, 0.0, "coat", 8.0, 1.0)
        self.assertEqual(self.apply(history, 0.5, "skirt", 4.1, 4.0), "coat")
        self.assertEqual(self.apply(history, 1.0, "skirt", 4.1, 4.0), "skirt")
        self.assertEqual(self.apply(history, 1.1, "coat", 7.0, 4.0), "coat")


if __name__ == "__main__":
    unittest.main()
