"""End-to-end review → training manifest tests on generated images and a local catalog."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from asoul_vision.annotation.dataset import Store, View, default_roi
from asoul_vision.annotation.imports import import_image
from asoul_vision.assets import write_json
from asoul_vision.data import training_records
from asoul_vision.dataset.sync import check_dataset, sync_dataset

LEFT, RIGHT = (0, 1, 32, 45), (36, 1, 68, 45)


class DatasetSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dataset = self.root / "dataset"
        self.catalog = self.root / "outfits.json"
        write_json(self.catalog, {"zv-0001": {"member": "bella", "name": "团服"},
                                  "zv-0002": {"member": "diana", "name": "团服"}})
        db = self.dataset / "review" / "labels.sqlite3"
        self.store = self.enterContext(closing(Store(db, dataset=self.dataset, catalog_path=self.catalog)))

    def image(self, index, *, other=False, color="purple"):
        # Change every background and BV. A near match can only be found from the annotated person.
        source = self.root / f"BV{index:010d}_0_000001000ms.png"
        img = Image.new("RGB", (70, 48), (index * 40, 10, 100))
        img.paste(color, LEFT)
        img.paste("cyan", (7, 10, 15, 18))
        if other:
            img.paste("red", RIGHT)
        img.save(source)
        ident, = import_image(self.store, source)
        sheet = self.store.load(ident)
        sheet.member, sheet.outfit_id = "bella", "zv-0001"
        sheet.views = [View(LEFT, Image.new("L", (32, 44), 255), default_roi(LEFT),
                            cloth_mask=Image.new("L", (32, 44), 100))]
        self.store.save(sheet)
        if other:
            person = self.store.add_person(sheet, View(RIGHT, Image.new("L", (32, 44), 255), default_roi(RIGHT)))
            person.member, person.outfit_id = "diana", "zv-0002"
            self.store.save(person)
        return sheet.sha256

    def sheets(self, key):
        return [self.store.load(r[0]) for r in self.store.db.execute(
            "SELECT id FROM sheets WHERE sha256=? ORDER BY id", (key,))]

    def sync(self, dry_run=False):
        return sync_dataset(self.dataset, catalog_path=self.catalog, dry_run=dry_run)

    def rows(self):
        return {r["id"]: r for r in training_records(self.dataset)}

    def snapshot(self):
        return {p.relative_to(self.dataset): p.read_bytes() for p in self.dataset.rglob("*")
                if p.is_file() and p.relative_to(self.dataset).parts[0] != "review"}

    def set_split(self, key, split):
        partition = self.dataset / "training-partition.json"
        plan = json.loads(partition.read_text("utf8"))
        plan["image_overrides"][key] = split
        write_json(partition, plan)

    def test_approval_sync_preview_and_idempotence(self):
        key = self.image(1, other=True)
        self.assertFalse(self.sync(dry_run=True)["added"])
        self.store.approve(self.sheets(key))
        preview = self.sync(dry_run=True)
        self.assertEqual((preview["added"], preview["people"]), (1, 2))
        self.assertFalse(self.snapshot())
        self.assertIsNone(self.store.db.execute(
            "SELECT value FROM settings WHERE key='training_source_id'").fetchone())
        result = self.sync()
        self.assertEqual((result["images"], result["people"], result["added"]), (1, 2, 1))
        row = self.rows()[key]
        self.assertEqual(row["source"], "BV0000000001")
        self.assertEqual(row["original_name"], "BV0000000001_0_000001000ms.png")
        self.assertFalse(row.get("annotation_scope"))
        self.assertEqual([p["outfit_id"] for p in row["people"]], ["zv-0001", "zv-0002"])
        self.assertEqual(row["people"][0]["roi"], list(default_roi(LEFT)))
        self.assertTrue((self.dataset / row["people"][0]["clothing_mask"]).exists())
        self.assertEqual(check_dataset(self.dataset, catalog_path=self.catalog)["people"], 2)
        before = self.snapshot()
        self.assertEqual(self.sync()["unchanged"], 1)
        self.assertEqual(self.snapshot(), before)

    def test_other_review_database_cannot_retire_images(self):
        key = self.image(1)
        self.store.approve(self.sheets(key))
        self.sync()
        self.store.delete_image(self.sheets(key))
        before = self.snapshot()
        with self.store.db:
            self.store.db.execute("UPDATE settings SET value='other' WHERE key='training_source_id'")
        for preview in (True, False):
            with self.assertRaisesRegex(ValueError, "不匹配"):
                self.sync(dry_run=preview)
            self.assertEqual(self.snapshot(), before)

    def test_new_outfit_is_balanced_once_and_reapproval_preserves_training_too(self):
        keys = [self.image(i, color=(22 * i, 10, 250 - 22 * i)) for i in range(10)]
        for key in keys:
            self.store.approve(self.sheets(key))
        preview = self.sync(dry_run=True)
        self.assertFalse(self.snapshot())
        self.assertEqual(preview["outfit_splits"], {"zv-0001": {"train": 8, "val": 1, "test": 1}})
        result = self.sync()
        self.assertEqual(result["added_splits"], preview["added_splits"])
        frozen = {k: r["split"] for k, r in self.rows().items()}
        for k, split in frozen.items():
            if split == "train":
                self.store.return_to_pending(self.sheets(k))
        self.sync()
        for k, split in frozen.items():
            if split == "train":
                self.store.approve(self.sheets(k))
        self.sync()
        self.assertEqual({k: r["split"] for k, r in self.rows().items()}, frozen)
        before = self.snapshot()
        self.assertFalse(self.sync()["updated"])
        self.assertEqual(before, self.snapshot())

    def test_supplemental_frames_fill_missing_splits_without_moving_old_rows(self):
        first = self.image(1)
        self.store.approve(self.sheets(first))
        self.sync()
        for i, color in enumerate(["purple", "green", "orange"], 2):
            self.store.approve(self.sheets(self.image(i, color=color)))
        self.assertEqual(self.sync()["splits"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(self.rows()[first]["split"], "train")

    def test_legacy_dataset_distinguishes_last_deletion_from_a_fresh_empty_database(self):
        key = self.image(1)
        self.store.approve(self.sheets(key))
        self.sync()
        (self.dataset / "splits/source.json").unlink()
        with self.store.db:
            self.store.db.execute("DELETE FROM settings WHERE key='training_source_id'")

        other = self.root / "unrelated"
        with closing(Store(other / "review/labels.sqlite3", dataset=other, catalog_path=self.catalog)):
            pass
        for name in ("annotations.jsonl", "training-partition.json"):
            (other / name).write_bytes((self.dataset / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "共同来源"):
            sync_dataset(other, catalog_path=self.catalog)
        self.assertEqual((other / "annotations.jsonl").read_bytes(), (self.dataset / "annotations.jsonl").read_bytes())
        self.store.delete_image(self.sheets(key))
        self.assertEqual(self.sync()["removed"], 1)
        self.assertFalse(self.rows())

    def test_full_scene_reviews_follow_training_partition_and_approved_boxes(self):
        colors = ("red", "green", "blue", "purple", "orange", "black")
        keys = [self.image(i, color=color) for i, color in enumerate(colors, 1)]
        valid, stale, returned, test, held, pending = keys
        for key in keys:
            sheets = self.sheets(key)
            if key == valid:
                sheets[0].is_complete = False
            self.store.approve(sheets)
        self.sync()
        context = self.dataset / "splits/context.json"
        self.assertEqual(json.loads(context.read_text("utf8"))["train_reviewed_full_frames"], [])
        entries = [dict(frame=k, boxes=[list(LEFT)]) for k in keys]
        write_json(context, dict(version=1, train_reviewed_full_frames=entries))
        self.store.return_to_pending(self.sheets(returned))
        revised = self.sheets(stale)
        revised[0].views = [View(RIGHT, Image.new("L", (32, 44), 255), default_roi(RIGHT))]
        self.store.approve(revised)
        self.store.add_person(self.sheets(pending)[0], View(RIGHT, Image.new("L", (32, 44), 255), default_roi(RIGHT)))
        self.set_split(test, "test")
        selection = self.dataset / "splits/selection.json"
        plan = json.loads(selection.read_text("utf8"))
        plan["exclude_from_fit"][held] = "reserved"
        write_json(selection, plan)
        self.sync(dry_run=True)
        self.assertEqual(json.loads(context.read_text("utf8"))["train_reviewed_full_frames"], entries)
        self.sync()
        self.assertEqual(self.rows()[valid]["annotation_scope"], "outfit_cards")
        self.assertEqual(json.loads(context.read_text("utf8")), dict(version=1, train_reviewed_full_frames=entries[:1]))

    def test_return_partial_annotation_and_permanent_deletion(self):
        key = self.image(1, other=True)
        self.store.approve(self.sheets(key))
        self.sync()
        before = self.snapshot()
        self.store.return_to_pending(self.sheets(key))
        self.assertEqual(self.sync(dry_run=True)["removed"], 1)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.sync()["removed"], 1)
        self.assertFalse(self.rows())
        sheets = self.sheets(key)
        self.assertEqual(len(sheets), 2)
        self.store.delete_region(sheets, sheets[1], sheets[1].views[0])
        self.store.approve(self.sheets(key))
        self.assertEqual(self.sync()["people"], 1)
        row = self.rows()[key]
        self.assertEqual(row["annotation_scope"], "outfit_cards")
        self.store.delete_image(self.sheets(key))
        self.assertEqual(self.sync()["removed"], 1)
        self.assertFalse((self.dataset / row["image"]).exists())
        self.assertTrue((self.root / row["original_name"]).is_file())

    def test_matching_foreground_in_different_groups_cannot_cross_test_boundary(self):
        held = self.image(1, other=True)
        self.store.approve(self.sheets(held))
        self.sync()
        self.set_split(held, "test")
        near = self.image(2, color=(129, 0, 129))
        other = self.image(3, color="orange")
        for key in (near, other):
            self.store.approve(self.sheets(key))
        preview = self.sync(dry_run=True)
        self.assertEqual(preview["splits"], {"test": 2, "train": 1})
        self.assertEqual(self.sync()["splits"], preview["splits"])
        rows = self.rows()
        self.assertNotEqual(rows[held]["group"], rows[near]["group"])
        self.assertEqual((rows[held]["split"], rows[near]["split"], rows[other]["split"]),
                         ("test", "test", "train"))
        self.assertEqual(self.sync()["unchanged"], 3)

    def test_reapproving_after_sync_preserves_test_assignment(self):
        key = self.image(1)
        self.store.approve(self.sheets(key))
        self.sync()
        self.set_split(key, "test")
        self.assertEqual(self.sync()["splits"], {"test": 1})
        self.store.return_to_pending(self.sheets(key))
        self.assertEqual(self.sync()["removed"], 1)
        self.store.approve(self.sheets(key))
        self.assertEqual(self.sync(dry_run=True)["splits"], {"test": 1})
        self.assertEqual(self.sync()["splits"], {"test": 1})
        self.assertEqual(self.rows()[key]["split"], "test")

    def test_returned_stress_test_stays_excluded_from_fitting(self):
        key = self.image(1)
        self.store.approve(self.sheets(key))
        self.sync()
        selection = self.dataset / "splits/selection.json"
        plan = json.loads(selection.read_text("utf8"))
        plan["exclude_from_fit"][key] = "reserved stress test"
        write_json(selection, plan)
        self.sync()
        self.store.return_to_pending(self.sheets(key))
        self.assertEqual(self.sync()["removed"], 1)
        self.store.approve(self.sheets(key))
        near = self.image(2, color=(129, 0, 129))
        self.store.approve(self.sheets(near))
        self.sync()
        excluded = json.loads(selection.read_text("utf8"))["exclude_from_fit"]
        self.assertIn(key, excluded)
        self.assertIn(near, excluded)
