"""Public guide builds use the shared outfit directory and aggregate statistics only."""

import json
import sqlite3
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from asoul_vision.catalog import load_outfits
from tools import build_site, gallery

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


class OutfitGuideTests(unittest.TestCase):
    def test_sheet_preview_uses_only_eligible_views(self):
        small = dict(outfit_id="zv-0001", box=[0, 0, 20, 22], mask="a.png")
        unmasked = dict(outfit_id="zv-0001", box=[0, 0, 60, 60])
        large = dict(outfit_id="zv-0001", box=[0, 0, 42, 42], mask="b.png")
        row = dict(source="reference-sheet", people=[small, unmasked, large])
        self.assertEqual(gallery.representative([(row, small)]), (row, small))
        self.assertEqual(gallery.representative([(row, small), (row, large)]), (row, large))

    def test_checked_in_previews_are_single_cards(self):
        root = ROOT / "site"
        roster = load_outfits(ROOT / "catalog/outfits.json")
        self.assertFalse((root / "media/catalog.json").exists())
        previews = list((root / "media").glob("zv-*.webp"))
        self.assertTrue(previews)
        for path in previews:
            self.assertIn(path.stem, roster)
            with Image.open(path) as image:
                self.assertEqual(image.size, (320, 360))
                self.assertEqual(image.n_frames, 1)

    def test_all_outfit_routes_and_video_counts(self):
        stats = read(ROOT / "site/stats.json")
        recordings = read(ROOT / "site/recordings.json")
        counts = Counter(key for row in recordings for key in set(row["outfits"]))
        roster = load_outfits(ROOT / "catalog/outfits.json")
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "dist"
            build_site.build(output)
            public = read(output / "media/catalog.json")
            self.assertEqual(set(public), {"images", "outfits"})
            self.assertEqual(public["images"], stats["images"])
            items = {item["id"]: item for item in public["outfits"]}
            self.assertEqual(set(items), set(roster))
            self.assertIn("gallery.js?v=", (output / "index.html").read_text("utf8"))
            for key, item in roster.items():
                preview = f"{key}.webp" if (ROOT / "site/media" / f"{key}.webp").is_file() else None
                self.assertEqual(
                    items[key],
                    dict(
                        item,
                        route=key,
                        count=stats["counts"].get(key, 0),
                        preview=preview,
                        video_count=counts[key],
                    ),
                )
                page = (output / key / "index.html").read_text("utf8")
                self.assertIn('<base href="../">', page)
                self.assertIn(f'data-outfit="{key}"', page)


class TemporaryGuideTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.output = root / "output"
        self.site = root / "site"
        self.catalog = root / "outfits.json"
        self.roster = {
            "zv-0001": {"member": "bella", "name": "团服"},
            "zv-0002": {"member": "diana", "name": "团服"},
            "zv-0003": {"member": "eileen", "name": "新衣款"},
        }
        for name in ("index.html", *build_site.ASSETS):
            destination = self.site / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / "site" / name).read_bytes())
        write(self.catalog, self.roster)
        write(self.site / "recordings.json", [])
        write(self.site / "stats.json", {"images": 1, "counts": {"zv-0001": 1}})
        self.enterContext(patch.object(build_site, "SITE", self.site))
        for module in (gallery, build_site):
            self.enterContext(patch.object(module, "CATALOG", self.catalog))

    def test_rename_changes_display_name_and_cache_key_without_breaking_links(self):
        build_site.build(self.output)
        page = self.output / "zv-0001/index.html"
        previous = page.read_text("utf-8")
        self.roster["zv-0001"]["name"] = "改名 / 特别款"
        write(self.catalog, self.roster)
        build_site.build(self.output)
        self.assertNotEqual(previous, page.read_text("utf-8"))
        items = {item["id"]: item for item in read(self.output / "media/catalog.json")["outfits"]}
        self.assertEqual(items["zv-0001"]["name"], "改名 / 特别款")
        self.assertEqual(items["zv-0002"]["name"], "团服")
        self.assertEqual(items["zv-0003"]["count"], 0)
        self.assertIsNone(items["zv-0003"]["preview"])

    def test_recording_points_survive_rebuild_and_rename(self):
        record = dict(bvid="BV1xx411c7mA", date="2026-01-01", title="场次", up="频道",
                      outfits={"zv-0001": [1, 0], "zv-0002": [2, 60]})
        write(self.site / "recordings.json", [record])
        build_site.build(self.output)
        self.roster["zv-0001"]["name"] = "改名"
        write(self.catalog, self.roster)
        build_site.build(self.output)
        self.assertEqual(read(self.output / "media/recordings.json"), [record])
        for key, point in record["outfits"].items():
            (item,) = read(self.output / "media/videos" / key / "1.json")
            self.assertEqual([item["part"], item["seconds"]], point)

    def test_recording_requires_a_confirmed_outfit(self):
        for points in ({}, []):
            with self.subTest(outfits=points):
                record = dict(bvid="BV1xx411c7mA", date="2026-01-01", title="场次",
                              up="频道", outfits=points)
                write(self.site / "recordings.json", [record])
                with self.assertRaisesRegex(ValueError, "no confirmed outfits"):
                    build_site.build(self.output)

    def test_invalid_timestamp_does_not_replace_last_good_site(self):
        build_site.build(self.output)
        previous = (self.output / "index.html").read_bytes()
        for point in (None, [1], [0, 12], [1, -1], [True, 12], [1, 2.5]):
            with self.subTest(point=point):
                record = dict(bvid="BV1xx411c7mA", date="2026-01-01", title="场次",
                              up="频道", outfits={"zv-0001": point})
                write(self.site / "recordings.json", [record])
                with self.assertRaisesRegex(ValueError, "Invalid timestamp"):
                    build_site.build(self.output)
                self.assertEqual((self.output / "index.html").read_bytes(), previous)

    def test_recording_pages_omit_covers_and_rebuild(self):
        site, output = self.site, self.output
        keys = tuple(self.roster)
        assets = {"index.html", *build_site.ASSETS, "media/catalog.json", "media/recordings.json"}
        dates = [f"2026-01-{d:02}" for d in range(1, 13)] + ["2026-01-13T18:00", "2026-01-13T22:00"]
        rows = [
            dict(bvid="BV1xx411c7m" + c, date=date, title="录播 " + c, up="频道", outfits=[keys[0]])
            for c, date in zip("ABCDEFGHIJKLMN", dates)
        ]
        rows[0]["outfits"].append(keys[1])
        manifest = site / "recordings.json"
        manifest.write_text(json.dumps(rows), encoding="utf8")
        covers = site / "covers" / keys[0]
        covers.mkdir(parents=True)
        for row, ext in zip(rows, ("webp", "jpg", "jpeg", "png")):
            path = covers / f"{row['bvid']}.{ext}"
            Image.new("RGB", (16, 9)).save(path)
        (covers / "BV1xx411c7mZ.jpg").touch()
        (covers / "BV1xx411c7mE.txt").touch()
        for name in ("annotations.jsonl", "media/scene-1-mask.png", "media/scene-1.webp",
                     "review.html", "media/temporary.html"):
            (site / name).touch()
        build_site.build(output)
        self.assertFalse((output / "review.html").exists())
        self.assertFalse((output / "media/temporary.html").exists())

        archive = read(output / "media/recordings.json")
        self.assertEqual([r["bvid"] for r in archive], [r["bvid"] for r in reversed(rows)])
        self.assertEqual(archive[-1]["outfits"], dict.fromkeys(keys[:2]))
        directory = output / "media/recordings"
        self.assertEqual(read(directory / "1.json"), archive[:12])
        self.assertEqual(read(directory / "2.json"), archive[12:])
        self.assertEqual(read(directory / f"{archive[-1]['bvid']}.json"), dict(page=2, record=archive[-1]))
        videos = output / "media/videos"
        pages = [json.loads((videos / keys[0] / f"{n}.json").read_text("utf8")) for n in (1, 2)]
        self.assertEqual([len(page) for page in pages], [12, 2])
        expected = [
            dict(bvid=r["bvid"], date=r["date"], title=r["title"], up=r["up"])
            for r in reversed(rows)
        ]
        self.assertEqual(pages[0] + pages[1], expected)
        shared = json.loads((videos / keys[1] / "1.json").read_text("utf8"))
        self.assertEqual(shared, [expected[-1]])
        self.assertFalse((videos / keys[2] / "1.json").exists())
        copied = {p.relative_to(output).as_posix() for p in (output / "covers").rglob("*") if p.is_file()}
        self.assertFalse(copied)

        for name in ("plates/zv-0001-0.webp", "bella-旧名/index.html"):
            (output / name).parent.mkdir(parents=True)
            (output / name).touch()
        manifest.write_text("[]", encoding="utf8")
        build_site.build(output)
        files = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
        routes = {f"{key}/index.html" for key in keys}
        self.assertEqual(files, assets | routes)

    def test_refresh_counts_approved_views_even_before_training_sync(self):
        dataset = self.site.parent / "training"
        review = dataset / "review"
        review.mkdir(parents=True)
        write(dataset / "annotations.jsonl", {"people": []})
        with closing(sqlite3.connect(review / "labels.sqlite3")) as db:
            db.executescript("""
                CREATE TABLE sheets(id, sha256, member, outfit_id, status);
                CREATE TABLE views(sheet);
                INSERT INTO sheets VALUES (1, 'a', 'bella', 'zv-0001', 'known'),
                    (2, 'a', 'diana', 'zv-0002', 'known'), (3, 'b', 'bella', 'zv-0001', 'pending');
                INSERT INTO views VALUES (1), (1), (2), (3);
            """)
        gallery.build(dataset, self.site / "media")
        self.assertEqual(read(self.site / "stats.json"),
                         {"images": 1, "counts": {"zv-0001": 2, "zv-0002": 1}})

    def test_refresh_keeps_existing_preview_and_only_exports_aggregates(self):
        dataset = self.site.parent / "training"
        dataset.mkdir()
        media = self.site / "media"
        preview = media / "zv-0001.webp"
        preview.write_bytes(b"hand-picked")
        Image.new("RGB", (150, 90), color="white").save(dataset / "private.png")
        Image.new("L", (50, 80), color=255).save(dataset / "mask.png")
        row = dict(
            source="private",
            image="private.png",
            people=[
                dict(member="bella", outfit_id="zv-0001"),
                dict(member="diana", outfit_id="zv-0002", mask="mask.png", box=[50, 0, 100, 80]),
                dict(member="eileen", outfit_id="zv-0003", mask_kind="box"),
            ],
        )
        write(dataset / "annotations.jsonl", row)
        gallery.build(dataset, media)
        self.assertEqual(
            read(self.site / "stats.json"), {"images": 1, "counts": dict.fromkeys(self.roster, 1)}
        )
        self.assertEqual(preview.read_bytes(), b"hand-picked")
        with Image.open(media / "zv-0002.webp") as card:
            self.assertEqual(card.size, (320, 360))
        self.assertFalse((media / "catalog.json").exists())
        self.assertFalse((media / "zv-0003.webp").exists())
        build_site.build(self.output)
        self.assertNotIn("private", (self.output / "media/catalog.json").read_text("utf8"))
        self.assertFalse((self.output / "stats.json").exists())

    def test_private_fields_or_invalid_counts_do_not_replace_valid_pages(self):
        build_site.build(self.output)
        path = self.output / "media/catalog.json"
        original = path.read_bytes()
        for extra in (
            {"sources": ["private"]},
            {"counts": {"zv-9999": 1}},
            {"counts": {"zv-0001": -1}},
            {"counts": {"zv-0001": True}},
        ):
            with self.subTest(extra=extra):
                write(self.site / "stats.json", {"images": 1, "counts": {}, **extra})
                with self.assertRaises(ValueError):
                    build_site.build(self.output)
                self.assertEqual(path.read_bytes(), original)
