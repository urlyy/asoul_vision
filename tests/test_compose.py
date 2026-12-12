"""Full gallery fitting must leave both reviewed sources intact."""

import json
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from asoul_vision.annotation.dataset import Store, View, default_roi
from asoul_vision.annotation.imports import import_image
from asoul_vision.assets import digest, write_json
from asoul_vision.data import training_records
from asoul_vision.dataset.compose import compose_dataset
from asoul_vision.dataset.sync import check_dataset, sync_dataset
from asoul_vision.training.outfit.data import read_splits
from asoul_vision.training.person.samples import Examples

BOX = (4, 2, 36, 46)


def read(path):
    return json.loads(path.read_text("utf8"))


def snapshot(root):
    return {path.relative_to(root): digest(path) for path in root.rglob("*") if path.is_file()}


class ComposeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.gallery = self.root / "gallery"
        self.calibration = self.root / "calibration"
        self.output = self.root / "work" / "composed"
        self.catalog = self.root / "outfits.json"
        write_json(
            self.catalog,
            {"zv-0001": {"member": "bella", "name": "团服"}, "zv-0002": {"member": "diana", "name": "团服"}},
        )
        self.enterContext(patch("asoul_vision.catalog.CATALOG", self.catalog))

    def populate(self, dataset, *colors, first=1, other=False):
        ids = []
        with closing(
            Store(dataset / "review/labels.sqlite3", dataset=dataset, catalog_path=self.catalog)
        ) as store:
            for number, color in enumerate(colors, first):
                path = self.root / f"BV{number:010d}_0_000001000ms.png"
                image = Image.new("RGB", (60, 50), (number, 120, 53))
                image.paste(color, BOX)
                image.paste("cyan", (7, 7, 17, 12))
                image.save(path)
                (ident,) = import_image(store, path)
                sheet = store.load(ident)
                sheet.member, sheet.outfit_id = ("diana", "zv-0002") if other else ("bella", "zv-0001")
                sheet.views = [
                    View(
                        BOX,
                        Image.new("L", (32, 44), 255),
                        default_roi(BOX),
                        cloth_mask=Image.new("L", (32, 44), 120),
                    )
                ]
                store.save(sheet)
                store.approve([store.load(ident)])
                ids.append(sheet.sha256)
        sync_dataset(dataset, catalog_path=self.catalog)
        return ids

    def revise(self, root, edits):
        rows = list(training_records(root))
        for row in rows:
            row.update(edits.get(row["id"], {}))
        annotation = root / "annotations.jsonl"
        annotation.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf8")
        partition = root / "training-partition.json"
        plan = read(partition)
        plan["annotations_sha256"] = digest(annotation)
        plan["image_overrides"] = {r["id"]: r["split"] for r in rows}
        plan["groups"].update({r["group"]: r["split"] for r in rows})
        write_json(partition, plan)
        path = root / "splits/selection.json"
        selection = read(path)
        selection.update(annotations_sha256=digest(annotation), partition_sha256=digest(partition))
        write_json(path, selection)

    def test_all_old_splits_and_reviewed_cards_join_training(self):
        a, b, c = self.populate(self.gallery, "red", "blue", "yellow")
        (v,) = self.populate(self.calibration, "green", first=4)
        self.revise(
            self.gallery,
            {
                a: dict(split="test"),
                b: dict(split="val", kind="sheet"),
                c: dict(annotation_scope="outfit_cards", group="shared"),
            },
        )
        self.revise(self.calibration, {v: dict(group="shared")})
        path = self.gallery / "splits/selection.json"
        selection = read(path)
        entry = dict(frame=a, person=0, box=list(BOX))
        selection.update(
            exclude_from_fit={c: "pose"},
            validation_pose_frames=[c],
            test_camera_closeups=[entry],
            train_replay=[a, "gone"],
            train_pose_cutouts=[dict(entry, frame=c)],
        )
        write_json(path, selection)
        context = dict(frame=c, boxes=[list(BOX)])
        write_json(
            self.gallery / "splits/context.json",
            dict(
                train_reviewed_full_frames=[
                    context,
                    dict(frame=b, boxes=[list(BOX)]),
                    dict(frame=a, boxes=[]),
                    dict(frame=v, boxes=[list(BOX)]),
                ]
            ),
        )
        before = [snapshot(source) for source in (self.gallery, self.calibration)]
        result = compose_dataset(self.gallery, self.calibration, self.output)
        self.assertEqual(result["splits"], {"train": 3, "val": 1})
        self.assertEqual(check_dataset(self.output)["people"], 4)
        data = Examples(self.output)
        self.assertEqual(data.excluded, set())
        self.assertEqual(data.full_frames("test"), [])
        self.assertEqual(data.plan["train_replay"], [a])
        self.assertEqual(data.plan["test_camera_closeups"], [])
        self.assertEqual(data.plan["validation_pose_frames"], [])
        self.assertEqual(data.plan["train_pose_cutouts"][0]["frame"], c)
        self.assertEqual(read(self.output / "splits/context.json")["train_reviewed_full_frames"], [context])
        train, val = read_splits(self.output, self.output / "splits/selection.json")
        self.assertEqual({r["id"] for r in train}, {a, b, c})
        self.assertEqual([r["id"] for r in val], [v])
        self.assertFalse((self.output / "review").exists())
        self.assertEqual(before, [snapshot(source) for source in (self.gallery, self.calibration)])

    def test_matching_image_ids_or_foregrounds_are_rejected(self):
        self.populate(self.gallery, "purple")
        self.populate(self.calibration, "purple")
        with self.assertRaisesRegex(ValueError, "Image ID"):
            compose_dataset(self.gallery, self.calibration, self.output)
        other = self.root / "similar"
        self.populate(other, (129, 0, 129), first=3)
        with self.assertRaisesRegex(ValueError, "Near-duplicate"):
            compose_dataset(self.gallery, other, self.output)
        self.assertFalse(self.output.exists())

    def test_sync_rejects_composed_dataset_even_with_an_empty_review_database(self):
        self.populate(self.gallery, "red")
        self.populate(self.calibration, "blue")
        compose_dataset(self.gallery, self.calibration, self.output)
        with self.assertRaisesRegex(ValueError, "组合"):
            sync_dataset(self.output, catalog_path=self.catalog)
        self.assertFalse((self.output / "review").exists())
        with closing(
            Store(self.output / "review/labels.sqlite3", dataset=self.output, catalog_path=self.catalog)
        ):
            pass
        before = snapshot(self.output)
        for preview in (True, False):
            with self.assertRaisesRegex(ValueError, "组合"):
                sync_dataset(self.output, dry_run=preview, catalog_path=self.catalog)
            self.assertEqual(snapshot(self.output), before)

    def test_unseen_calibration_class_and_incomplete_frames_are_rejected(self):
        self.populate(self.gallery, "red")
        (v,) = self.populate(self.calibration, "blue", other=True)
        with self.assertRaisesRegex(ValueError, "absent"):
            compose_dataset(self.gallery, self.calibration, self.output)
        for edits in (dict(kind="sheet"), dict(kind="frame", annotation_scope="outfit_cards")):
            self.revise(self.calibration, {v: edits})
            with self.assertRaisesRegex(ValueError, "fully annotated"):
                compose_dataset(self.gallery, self.calibration, self.output)
        self.assertFalse(self.output.exists())

    def test_reject_existing_and_nested_paths(self):
        self.populate(self.gallery, "red")
        self.populate(self.calibration, "blue")
        for root in (self.gallery, self.calibration):
            with self.assertRaises(FileExistsError):
                compose_dataset(self.gallery, self.calibration, root)
            with self.assertRaises(ValueError):
                compose_dataset(self.gallery, self.calibration, root / "inside")
            self.assertFalse((root / "inside").exists())

    def test_cross_volume_copy_and_no_partial_output_on_failure(self):
        self.populate(self.gallery, "red")
        self.populate(self.calibration, "blue")
        with (
            patch("asoul_vision.dataset.compose._commit", side_effect=OSError("full")),
            self.assertRaises(OSError),
        ):
            compose_dataset(self.gallery, self.calibration, self.output)
        self.assertFalse(self.output.exists())
        with patch("asoul_vision.dataset.sync.os.link", side_effect=OSError("different volumes")):
            compose_dataset(self.gallery, self.calibration, self.output)
        self.assertEqual(check_dataset(self.output)["images"], 2)
