"""Review storage, backup migration and prelabelling. Never use a real review library."""

from contextlib import closing
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from asoul_vision.annotation import migrate_legacy, prelabel
from asoul_vision.annotation.dataset import Store, View, default_roi, png_bytes, source_key, source_name
from asoul_vision.annotation.imports import image_paths, import_image
from asoul_vision.assets import digest

LEFT, RIGHT = (0, 0, 6, 10), (6, 0, 12, 10)


def view(box, **options):
    return View(box, Image.new("L", (6, 10), 255), default_roi(box), **options)


class ReviewFixture(unittest.TestCase):
    def setUp(self):
        self.dataset = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalog = self.dataset / "outfits.json"
        self.catalog.write_text(json.dumps({
            "zv-0001": {"member": "bella", "name": "团服"},
            "zv-0002": {"member": "diana", "name": "团服"},
        }), encoding="utf-8")
        self.source = self.dataset / "原图" / "子目录" / "BV123_0_000551300ms.png"
        self.source.parent.mkdir(parents=True)
        Image.new("RGB", (12, 10), "blue").save(self.source)
        self.path = self.dataset / "review" / "labels.sqlite3"
        self.path.parent.mkdir()

    def open(self, **options):
        return self.enterContext(closing(Store(self.path, catalog_path=self.catalog, **options)))


class ReviewTests(ReviewFixture):
    def setUp(self):
        super().setUp()
        self.store = self.open()
        self.ident, = import_image(self.store, self.source)
        self.sheet = self.store.load(self.ident)

    def test_import_delete_and_reimport(self):
        self.assertEqual(list(image_paths([self.source.parent.parent])), [self.source])
        self.assertIn(self.source.name, self.sheet.notes)
        self.assertEqual(source_name(self.sheet.path, self.sheet.notes), self.source.name)
        self.assertEqual(source_name("@frames/abc.png#p1/#person/id", ""), "abc.png")
        self.assertEqual(source_name("旧目录/设定图.png"), "设定图.png")
        self.assertEqual(source_name("@frames/abc.png", "D:\\原图\\BV123.png\n预标复查"), "BV123.png")
        self.assertFalse(self.sheet.views)
        managed = self.store.resolve_source(self.sheet.path)
        self.assertEqual(managed.read_bytes(), self.source.read_bytes())
        self.sheet.views = [view(LEFT)]
        self.store.save(self.sheet)
        second = self.store.add_person(self.sheet, view(RIGHT))
        self.assertEqual(import_image(self.store, self.source), [self.ident, second.id])
        with self.assertRaises(ValueError):
            self.store.delete_image([self.sheet])
        self.store.delete_region([self.sheet, second], second, second.views[0])
        self.assertTrue(managed.exists())
        remaining = self.store.load(self.ident)
        self.assertFalse(remaining.is_complete)
        self.assertEqual(len(self.store.list_sheets()), 1)
        self.store.delete_image([remaining])
        self.assertFalse(managed.exists())
        self.assertTrue(self.source.exists())
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM views").fetchone()[0], 0)
        self.assertGreater(import_image(self.store, self.source)[0], second.id)

    def test_independent_labels_revisions_and_renames(self):
        self.sheet.views = [view(LEFT, seq=0), view(RIGHT, seq=5)]
        self.sheet.member = "bella"
        self.sheet.outfit_id = "zv-0001"
        self.store.save(self.sheet)
        entry = self.store.catalog.list("bella")[0]
        self.store.catalog.set_preview(entry, self.ident, 5)
        first, second = self.store.split_people(
            self.sheet, [replace(self.sheet, views=[item]) for item in self.sheet.views])
        self.assertEqual((first.id, second.views[0].seq), (self.ident, 5))
        self.assertEqual(self.store.catalog.preview_sample(entry.id)[0], second.id)
        self.assertEqual(source_key(second.path), source_key(first.path))
        with self.assertRaises(ValueError):
            self.store.save(replace(first, member="diana"))
        with self.assertRaises(ValueError):
            self.store.approve([self.sheet, second])
        self.assertEqual(self.store.load(second.id).status, "pending")
        self.store.approve([first, second])
        self.store.catalog.edit(entry, "新团服")
        approved = [self.store.load(i) for i in (first.id, second.id)]
        self.assertTrue(all(s.status == "known" and s.outfit_id == entry.id for s in approved))
        self.assertEqual(self.store.catalog.name(first.outfit_id), "新团服")
        self.store.return_to_pending(approved)
        self.assertTrue(all(r["status"] == "pending" and r["returned_at"] for r in self.store.list_sheets()))
        self.assertEqual(self.store.catalog.register("bella", "另一个"), "zv-0003")
        self.assertTrue(self.open(readonly=True).catalog.contains("bella", "zv-0003"))

    def test_late_ai_result_cannot_replace_concurrent_edits(self):
        stale = self.store.load(self.ident)
        self.sheet.views = [view(LEFT)]
        self.store.save(self.sheet)
        with self.assertRaises(ValueError):
            self.store.split_people(stale, [replace(stale, views=[view(RIGHT)])])
        self.assertEqual(self.store.load(self.ident).views[0].box, LEFT)
        self.assertEqual(len(self.store.list_sheets()), 1)

    def test_pending_ai_keeps_rejected_boxes_and_manual_edits(self):
        pipeline, sam = Mock(), Mock()
        pipeline.detector.boxes.return_value = [(RIGHT, .95), (LEFT, .76)]
        pipeline.classify.return_value = [
            {"member": "bella", "outfit_id": "zv-0001"},
            {"member": None, "outfit_id": None},
        ]
        mask = Image.new("L", (12, 10), 255)
        mask.paste(0, (0, 0, 12, 1))
        sam.mask.return_value = mask
        with patch.object(prelabel, "_pipeline", return_value=pipeline), \
                patch.object(prelabel, "_segmenter", return_value=sam):
            self.assertTrue(prelabel.suggest_frame(self.store, [self.sheet]))
            sam.encode.assert_called_once()
            self.assertEqual(sam.mask.call_count, 2)
            self.assertEqual(pipeline.classify.call_args.args[1], [LEFT, RIGHT])
            records = [self.store.load(row["id"]) for row in self.store.list_sheets()]
            self.assertTrue(all(s.status == "pending" for s in records))
            by_box = {s.views[0].box: s for s in records}
            self.assertEqual(by_box[LEFT].outfit_id, "zv-0001")
            self.assertFalse(by_box[RIGHT].outfit_id)
            by_box[RIGHT].manual_label = True
            by_box[RIGHT].views[0] = view(RIGHT, method="人工修正")
            self.store.save(by_box[RIGHT])
            self.assertFalse(prelabel.suggest_frame(self.store, records))
            pipeline.classify.assert_called_once()
            self.assertEqual(self.store.load(by_box[RIGHT].id).views[0].mask.getextrema(), (255, 255))


class ReviewMigrationTests(ReviewFixture):
    def setUp(self):
        super().setUp()
        self.external = self.path.parent / "gallery" / "设定图.png"
        self.external.parent.mkdir()
        self.external.write_bytes(self.source.read_bytes())
        self.mask = png_bytes(view(LEFT).mask)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE sheets(id INTEGER PRIMARY KEY, path,member,suggestion,outfit,status,width,height,
                                    notes,rev,sha256,nbytes,mtime,returned_at);
                CREATE TABLE views(sheet INTEGER REFERENCES sheets(id), seq,box,roi,mask,cloth,obsolete_field,method);
                CREATE TABLE member_outfits(id INTEGER PRIMARY KEY AUTOINCREMENT, member,name,revision);
                INSERT INTO member_outfits VALUES(11,'diana','团服',0);
                INSERT INTO settings VALUES('outfit_preview:11','4:7:[0, 0, 6, 10]');
                INSERT INTO settings VALUES('gallery','old');
            """)
            for ident, path, status in [(4, "设定图.png", "known"), (5, "@frames/x.png#p1", "known"),
                                        (9, "@frames/x.png#p2", "skip")]:
                db.execute("INSERT INTO sheets VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (ident, path, "diana", "", "团服", status, 12, 10, "来源", 12,
                            digest(self.source), self.source.stat().st_size, 0, ""))
                db.execute("INSERT INTO views VALUES(?,?,?,?,?,?,?,?)",
                           (ident, 7, json.dumps(LEFT), json.dumps(default_roi(LEFT)), self.mask, self.mask,
                            "旧值", "手动"))

    def migrate(self):
        return migrate_legacy(self.path, dataset=self.dataset, gallery=Path("gallery"), catalog_path=self.catalog)

    def test_skip_removal_seq_revision_preview_and_gallery_safety(self):
        self.assertEqual(self.migrate(), dict(migrated=True, skipped=1, sheets=2, views=2, known=2, pending=0))
        self.assertFalse(self.migrate()["migrated"])
        store = self.open()
        self.assertFalse(store.load(5).is_complete)
        sheet = store.load(4)
        self.assertEqual((sheet.id, sheet.rev, sheet.outfit_id), (4, 12, "zv-0002"))
        self.assertEqual((sheet.views[0].seq, sheet.views[0].roi), (7, default_roi(LEFT)))
        self.assertEqual(store.catalog.preview_sample("zv-0002")[5], 7)
        self.assertEqual(store.image(sheet).size, (12, 10))
        with self.assertRaises(ValueError):
            store.resolve_source("../outfits.json")
        row = store.db.execute("SELECT * FROM views WHERE sheet=4").fetchone()
        self.assertEqual((row["mask"], row["cloth"]), (self.mask, self.mask))
        self.assertNotIn("obsolete_field", row.keys())
        self.assertNotIn("outfit", store.db.execute("SELECT * FROM sheets").fetchone().keys())
        self.assertEqual(store.db.execute("SELECT seq FROM sqlite_sequence WHERE name='sheets'").fetchone()[0], 9)
        store.delete_image([sheet])
        self.assertTrue(self.external.is_file())

    def test_unmapped_label_rolls_back_without_touching_schema(self):
        self.catalog.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.migrate()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM sheets").fetchone()[0], 3)
            self.assertEqual(db.execute("SELECT obsolete_field FROM views LIMIT 1").fetchone()[0], "旧值")
            self.assertEqual(db.execute("SELECT name FROM member_outfits").fetchone()[0], "团服")


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "requires optional annotation dependencies")
class WindowTests(ReviewFixture):
    def test_review_and_reopen_multi_person_image(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, QThreadPool
        from PySide6.QtWidgets import QApplication
        from asoul_vision.annotation.approved_gui import ApprovedOutfitsDialog
        from asoul_vision.annotation.review_gui import ReviewWindow

        app = QApplication.instance() or QApplication([])
        store = self.open()
        window = ReviewWindow(store)
        self.addCleanup(window.close)
        window.report = Mock(side_effect=AssertionError)
        window.import_paths([self.source.parent])
        for box, member, ident in [(LEFT, "bella", "zv-0001"), (RIGHT, "diana", "zv-0002")]:
            window.canvas.boxDrawn.emit(box)
            window.member.setCurrentIndex(window.member.findData(member))
            window.outfit.setCurrentIndex(window.outfit.findData(ident))
        self.assertEqual([s.outfit_id for s in window.sheets], ["zv-0001", "zv-0002"])
        self.assertEqual(window.regions[1][1].roi, default_roi(RIGHT))
        self.assertEqual(window.regions[1][1].mask.size, (6, 10))
        window.brush_size.setValue(2)
        window.erase.click()
        window.canvas._begin_stroke(QPointF(7, 2))
        window.canvas.finish_gesture()
        self.assertEqual(window.canvas._preview_mask.getpixel((1, 2)), 0)
        self.assertEqual(store.load(window.current_sheet().id).views[0].method, "人工修正")
        sam = Mock()
        sam.mask.return_value = Image.new("L", (12, 10), 255)
        with patch.object(prelabel, "_pipeline", side_effect=AssertionError), \
                patch.object(prelabel, "_segmenter", return_value=sam):
            window.start_bulk_ai()
            self.assertEqual(window.future.result(timeout=10)[:3], (1, 0, 0))
            window.finish_job()
        window.accept_image()
        self.assertFalse(window.regions)
        window.start_sync()
        self.assertEqual(window.future.result(timeout=10)["people"], 2)
        window.finish_job()
        self.assertTrue((self.dataset / "annotations.jsonl").exists())
        gallery = ApprovedOutfitsDialog(store, window)
        self.assertEqual(gallery.images.count(), 2)
        self.assertEqual([gallery.images.item(i).text() for i in range(2)],
                         [self.source.name, self.source.name])
        tooltips = [gallery.images.item(i).toolTip() for i in range(2)]
        self.assertEqual({tip.splitlines()[0] for tip in tooltips}, {"贝拉 · 团服", "嘉然 · 团服"})
        self.assertTrue(all(self.source.name in tip.splitlines()[1] for tip in tooltips))
        gallery.images.setCurrentRow(0)
        gallery.push_back()
        self.assertEqual(gallery.images.count(), 0)
        gallery.close()
        QThreadPool.globalInstance().waitForDone()
        app.processEvents()
        window.refresh()
        self.assertEqual(len(window.regions), 2)
        self.assertTrue(all(s.status == "pending" for s in window.sheets))
        window.delete_region()
        self.assertEqual(len(window.regions), 1)
        self.assertFalse(window.sheets[0].is_complete)
