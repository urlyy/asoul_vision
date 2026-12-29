"""Run without a GPU, a training corpus, credentials or model weights."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from asoul_vision.assets import (
    CLASSIFIERS,
    RESOURCES,
    digest,
    verify_models,
    write_json,
    write_manifest,
)
from asoul_vision.training.cli import main, parser
from asoul_vision.training.measure import differences, evaluate
from asoul_vision.training.outfit.data import read_splits
from asoul_vision.training.outfit.fit_review import external_images, guarded_threshold
from asoul_vision.training.person.samples import Examples
from asoul_vision.training.workflow import check_initial_outfits, held_out_digest, sample_digest, stages


class WorkflowTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))

    def test_warm_start_allows_training_additions_only(self):
        rows = [dict(split="test", id="a"), dict(split="train", id="b"), dict(split="val", id="c")]
        signature = held_out_digest(rows, set())
        completed = {}
        for stage, folder in (("base", "B"), ("large", "L")):
            path = self.root / folder / "best.pt"
            path.parent.mkdir()
            path.write_bytes(stage.encode())
            completed[stage] = {str(path): digest(path)}
        write_json(self.root / "run.json", dict(config=dict(inputs={}), completed=completed))
        write_json(self.root / "held-out.json", dict(digest=signature, inputs={}))
        check_initial_outfits(self.root, held_out_digest(rows + [dict(split="train", id="d")], set()))
        with self.assertRaisesRegex(ValueError, "excluded"):
            check_initial_outfits(self.root, held_out_digest(rows, {"b"}))
        rows[1]["split"] = "test"
        with self.assertRaises(ValueError):
            check_initial_outfits(self.root, held_out_digest(rows, set()))
        path.write_bytes(b"other")
        with self.assertRaises(ValueError):
            check_initial_outfits(self.root, signature)

    def test_partial_frames_are_scored_on_reviewed_boxes_only(self):
        box = [1, 2, 5, 6]
        person = dict(box=box, member="bella", outfit_id="coat")
        partial = dict(split="test", image="part.png", annotation_scope="outfit_cards", people=[person])
        data = Mock(rows={"a": partial, "b": dict(partial, split="train")})
        data.full_frames.return_value = []
        pipe = Mock()
        pipe.classify.return_value = [person]
        args = Mock(dataset=self.root, split="test", clips=None, external=None, camera=False)
        with patch("asoul_vision.training.person.samples.Examples", return_value=data), \
                patch("asoul_vision.training.evaluate_catalog_pipeline.rgb", return_value="pixels"):
            result = evaluate(args, pipe)
        self.assertEqual(result, {"test_cards": {"frames": 1, "annotated": 1, "pair_correct": 1}})
        pipe.classify.assert_called_once_with("pixels", [box])
        pipe.predict.assert_not_called()

    def test_dry_run_never_writes_a_candidate_or_starts_a_worker(self):
        output = self.root / "run"
        args = ["train", "--base-backbone", "b", "--large-backbone", "l", "--output", str(output), "--dry-run"]
        with patch("subprocess.run") as launch:
            self.assertEqual(main(args), 0)
        launch.assert_not_called()
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "both"):
            main([*args, "--initial-n", "n.pt"])

    def test_fine_tuning_reuses_the_matching_outfit_checkpoint(self):
        args = parser().parse_args(["train", "--base-backbone", "b", "--large-backbone", "l",
                                    "--output", "run", "--initial-outfits", "previous", "--epochs", "3"])
        plan = list(stages(args))
        for step, size in zip(plan[:2], ("B", "L"), strict=True):
            self.assertEqual(step.argv[step.argv.index("--initial") + 1], Path("previous") / size / "best.pt")
        self.assertNotIn("--initial", plan[2].argv)

    def test_readout_uses_new_detector_and_both_final_pairs_are_calibrated(self):
        argv = [
            "train",
            "--base-backbone",
            "b",
            "--large-backbone",
            "l",
            "--output",
            "run",
            "--initial-n",
            "n.pt",
            "--initial-s",
            "s.pt",
            "--detectors",
            "incumbent",
        ]
        plan = {stage.name: stage for stage in stages(parser().parse_args(argv))}

        def option(stage, name):
            args = plan[stage].argv
            return args[args.index(name) + 1]

        for tag in ("base-readout", "large-readout", "proposals", "continued-policy"):
            self.assertEqual(option(tag, "--detector"), Path("run/person/n/person-yolo26n.onnx"))
        self.assertEqual(option("policy", "--detector"), Path("incumbent/person-yolo26n.onnx"))
        self.assertEqual(option("policy", "--output"), Path("run/models"))
        self.assertEqual(option("continued-policy", "--output"), Path("run/continued/models"))
        self.assertEqual(option("person-n", "--closeup-repeats"), 4)
        self.assertNotIn("--include-test", plan["proposals"].argv)

    def test_same_paths_with_corrected_masks_invalidate_cached_training(self):
        rows = [{"image": "image.jpg", "people": [{"mask": "mask.png"}]}]
        (self.root / "image.jpg").write_bytes(b"image")
        mask = self.root / "mask.png"
        mask.write_bytes(b"old")
        before = sample_digest(self.root, rows)
        mask.write_bytes(b"new")
        self.assertNotEqual(sample_digest(self.root, rows), before)

    def test_training_keeps_approved_people_while_validation_requires_complete_frames(self):
        rows = [
            dict(id=str(i), group=split, kind=kind, annotation_scope=scope, people=[dict(outfit_id=str(i))])
            for i, (split, kind, scope) in enumerate(
                [
                    ("train", "frame", None),
                    ("train", "sheet", None),
                    ("train", "frame", "outfit_cards"),
                    ("train", "frame", "outfit_cards"),
                    ("val", "frame", None),
                    ("val", "sheet", None),
                    ("val", "frame", "outfit_cards"),
                    ("test", "frame", None),
                ]
            )
        ]
        ann = self.root / "annotations.jsonl"
        ann.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf8")
        partition = self.root / "training-partition.json"
        write_json(
            partition, dict(groups={s: s for s in ("train", "val", "test")}, annotations_sha256=digest(ann))
        )
        selection = self.root / "splits/selection.json"
        write_json(
            selection,
            dict(
                partition_sha256=digest(partition),
                annotations_sha256=digest(ann),
                exclude_from_fit=["3"],
                train_pose_cutouts=[],
                test_camera_closeups=[],
                validation_pose_frames=["3"],
                test_pose_frames=[],
            ),
        )
        train, val = read_splits(self.root, selection)
        self.assertEqual([r["id"] for r in train], ["0", "1", "2"])
        self.assertEqual([r["id"] for r in val], ["4"])
        examples = Examples(self.root)
        self.assertEqual([r["id"] for r in examples.full_frames("train")], ["0"])
        self.assertEqual([r["id"] for r in examples.full_frames("test")], ["7"])
        ann.write_text("changed", "utf8")
        with self.assertRaisesRegex(ValueError, "selection"):
            read_splits(self.root, selection)

    def test_confirmed_unknowns_must_be_rejected_even_with_a_permissive_error_budget(self):
        scores = np.array([[9, 8], [7, 6], [6, 5], [4, 3], [3, 2]], np.float32)
        labels = np.array([0, -1, 0, -1, -1])
        groups = np.array(["full", "unknown", "upper22", "stranger", "tile"])
        selected = guarded_threshold(scores, labels, groups, 0.9, 0.99)
        self.assertEqual(selected["correct"], 1)
        self.assertEqual(selected["wrong"], 0)
        self.assertEqual(selected["gap_weight"], 0)
        self.assertEqual(selected["threshold"], 8.0)
        with self.assertRaises(ValueError):
            guarded_threshold(scores, labels, np.array(["test", *groups[1:]]))
        manifest = self.root / "unknown.json"
        write_json(manifest, [{"split": s, "image": s} for s in ("val", "train", "test")])
        self.assertEqual(list(external_images([manifest])), [Path("train")])

    def test_validation_only_and_no_negatives_allows_the_last_score(self):
        result = guarded_threshold(
            np.array([[2.0, 1.0], [3.0, 1.0]]), np.array([0, 0]), np.array(["full", "half"])
        )
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["threshold"], 2.0)

    def test_compare_checks_input_version_and_includes_zero_counts(self):
        before = dict(inputs={"a": "123"}, results={"val": dict(annotated=2, pair_correct=1, pair_wrong=1)})
        after = dict(inputs={"a": "123"}, results={"val": dict(annotated=2, pair_correct=2)})
        self.assertEqual(differences(before, after)["val"]["pair_wrong"], -1)
        after["inputs"]["a"] = "456"
        with self.assertRaises(ValueError):
            differences(before, after)

    def files(self, name):
        path = self.root / name / "models"
        path.mkdir(parents=True)
        for file in RESOURCES:
            if file.endswith(".onnx"):
                (path / file).write_bytes(f"{name}/{file}".encode())
        write_json(path / "review-policy.json", {"models": {n: digest(path / n) for n in CLASSIFIERS}})
        write_manifest(path)
        return path

    def test_promotion_requires_explicit_install_and_verified_backup(self):
        current, new = self.files("active"), self.files("candidate")
        old, target = verify_models(current), verify_models(new)
        backup = self.root / "backup/models"
        cmd = ["promote", "--candidate", str(new), "--models", str(current)]
        main(cmd)
        self.assertEqual(verify_models(current), old)
        with self.assertRaisesRegex(ValueError, "backup"):
            main([*cmd, "--apply"])
        main([*cmd, "--apply", "--backup", str(backup)])
        self.assertEqual(verify_models(current), target)
        self.assertEqual(verify_models(backup), old)

    def test_failed_install_restores_originals_and_preserves_backup(self):
        current, new = self.files("active"), self.files("candidate")
        backup = self.root / "backup/models"
        old = verify_models(current)
        replace = Path.replace

        def interrupted(source, target):
            if target == current.resolve() / CLASSIFIERS[0]:
                raise PermissionError("locked")
            return replace(source, target)

        with patch.object(Path, "replace", interrupted), self.assertRaises(PermissionError):
            main(
                [
                    "promote",
                    "--candidate",
                    str(new),
                    "--models",
                    str(current),
                    "--apply",
                    "--backup",
                    str(backup),
                ]
            )
        self.assertEqual(verify_models(current), old)
        self.assertEqual(verify_models(backup), old)
